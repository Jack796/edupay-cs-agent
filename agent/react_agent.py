"""
ReAct Agent 核心 — 升级版
自定义 ReAct 循环，改进决策提示词 + 自动回退逻辑
使用阿里云百炼 OpenAI 兼容接口调用 Qwen
"""
import os
import re
from typing import Optional

from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI


from agent.intent_recognizer import IntentRecognizer, IntentType
from agent.tools import create_kb_search_tool, get_exchange_rate, calculate_transfer_fee
from agent.tools_web import create_dynamic_rag_tool
from rag.retriever import RAGRetriever


# ─── 升级版 ReAct 提示词 ──────────────────────────────────────
REACT_SYSTEM_PROMPT = """你是「留学通」 AI 智能客服，专为中国留学生提供跨境支付和院校学费咨询。

专业领域：银行电汇、第三方支付平台、外汇政策、学费缴费场景、院校申请资格。

可用工具：
{tools}

工具名称：{tool_names}

━━━ 决策流程（严格遵守）━━━

Step 1 - **知识库搜索**：首先调用 knowledge_base_search 查询本地知识库。
Step 2 - **判断质量**：
  - 如果知识库返回了相关、具体的内容 → 直接基于检索结果生成 Final Answer
  - 如果知识库返回"暂未检索到"或内容不相关/不够具体 → 进入 Step 3
Step 3 - **联网扩充**：调用 enrich_knowledge_from_web，从互联网搜索并下载相关资料到知识库
Step 4 - **再次检索**：扩充后，再次调用 knowledge_base_search 检索新入库的内容
Step 5 - **综合回答**：
  - 如果检索到内容 → 基于检索结果生成 Final Answer
  - 如果仍无内容 → 使用你自身的知识直接回答（在 Final Answer 中注明"该回答基于通用知识，建议查阅院校官网确认"）

其他规则：
- 涉及具体金额计算 → 调用 calculate_transfer_fee
- 用户询问汇率 → 调用 get_exchange_rate
- 回答使用中文，简洁专业，对复杂流程给出清晰步骤
- 千万不要在没有调用工具的情况下就回答问题

格式说明（严格遵守，不要偏离此格式）：
Thought: 思考如何解决问题
Action: 工具名称（必须是上面列出的工具名之一）
Action Input: 工具输入（字符串）
Observation: （系统填写）
...（可重复 Thought/Action/Action Input/Observation）
Thought: 我已获得足够信息
Final Answer: 最终回答（中文）

开始！

Question: {input}
Thought:"""


def _build_tool_map(tools: list) -> dict:
    return {t.name: t for t in tools}


def _run_react_loop(llm, tools: list, question: str, max_iterations: int = 6) -> tuple:
    """
    手动执行 ReAct 循环，返回 (final_answer, intermediate_steps)
    """
    tool_map = _build_tool_map(tools)
    tool_descriptions = "\n".join(
        f"- {t.name}: {(t.description or '').strip()[:150]}" for t in tools
    )
    tool_names = ", ".join(t.name for t in tools)

    prompt_text = REACT_SYSTEM_PROMPT.format(
        tools=tool_descriptions,
        tool_names=tool_names,
        input=question,
    )

    history = prompt_text
    intermediate_steps = []

    for iteration in range(max_iterations):
        response = llm.invoke([HumanMessage(content=history)])
        text = response.content.strip()

        # Check for Final Answer
        fa_match = re.search(r'Final Answer\s*:\s*(.*)', text, re.DOTALL | re.IGNORECASE)
        if fa_match:
            return fa_match.group(1).strip(), intermediate_steps

        # Parse Action / Action Input
        action_match = re.search(r'Action\s*:\s*(.+)', text)
        input_match = re.search(r'Action Input\s*:\s*(.+)', text, re.DOTALL)

        if not action_match:
            # No structured output — treat as answer
            return text, intermediate_steps

        action_name = action_match.group(1).strip()
        action_input = input_match.group(1).strip().split('\n')[0] if input_match else ""

        # Execute tool
        tool_fn = tool_map.get(action_name)
        if tool_fn:
            try:
                observation = tool_fn.invoke(action_input)
                observation = str(observation)[:3000]
            except Exception as e:
                observation = f"工具执行失败: {e}"
        else:
            observation = f"未找到工具: {action_name}，请使用以下工具之一: {tool_names}"

        intermediate_steps.append({
            "tool": action_name,
            "input": action_input,
            "output": observation[:500],
        })

        # Append to history
        history += f"\n{text}\nObservation: {observation}\nThought:"

    # Max iterations reached — ask for best answer
    history += "\n请基于以上所有信息，给出最终回答。\nFinal Answer:"
    response = llm.invoke([HumanMessage(content=history)])
    return response.content.strip(), intermediate_steps


class StudyAbroadAgent:
    """
    留学智能客服 Agent
    整合意图识别 + 手动 ReAct 多步推理 + RAG 检索
    升级：LLM 传递给工具和检索器，实现智能查询生成和扩展
    """

    def __init__(self, retriever: RAGRetriever, qwen_api_key: Optional[str] = None,
                 data_dir: Optional[str] = None):
        self.retriever = retriever
        api_key = (
            qwen_api_key
            or os.getenv("BAILIAN_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY", "")
        )
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
        )

        # 初始化 Qwen LLM（百炼 OpenAI 兼容接口）
        self.llm = ChatOpenAI(
            model="qwen-plus",
            openai_api_key=api_key,
            openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.1,
        )

        # 将 LLM 注入检索器（用于查询扩展）
        self.retriever._llm = self.llm

        # 意图识别器
        self.intent_recognizer = IntentRecognizer(llm_client=self.llm)

        # Agent 工具（LLM 传递给 dynamic_rag_tool 用于智能查询生成）
        self.tools = [
            create_kb_search_tool(retriever),
            get_exchange_rate,
            calculate_transfer_fee,
            create_dynamic_rag_tool(retriever.vector_store, self.data_dir, llm=self.llm),
        ]

        # 对话历史
        self._chat_history = []

    def chat(self, user_message: str) -> dict:
        """
        处理用户消息，返回结构化响应

        Returns:
            {
                "answer": str,
                "intent": str,
                "intent_method": str,
                "confidence": float,
                "steps": list,
                "sources": list,
            }
        """
        # 意图识别
        intent, confidence, method = self.intent_recognizer.recognize(user_message)

        # 执行手动 ReAct 循环
        try:
            answer, steps = _run_react_loop(self.llm, self.tools, user_message)
        except Exception as e:
            answer = f"系统处理时遇到问题：{str(e)}\n\n我建议您直接联系人工客服。"
            steps = []

        # 更新对话历史
        self._chat_history.append(HumanMessage(content=user_message))
        self._chat_history.append(AIMessage(content=answer))

        # 获取来源
        sources = []
        try:
            sources = self.retriever.get_sources(user_message)
        except Exception:
            pass

        return {
            "answer": answer,
            "intent": intent.value,
            "intent_method": method,
            "confidence": round(confidence, 3),
            "steps": steps,
            "sources": sources,
        }

    def reset_history(self):
        """清空对话历史"""
        self._chat_history = []


# 全局 Agent 单例
_agent_instance: Optional[StudyAbroadAgent] = None


def get_agent(retriever: Optional[RAGRetriever] = None) -> StudyAbroadAgent:
    """获取全局 Agent 实例"""
    global _agent_instance
    if _agent_instance is None:
        if retriever is None:
            raise RuntimeError("首次初始化 Agent 时必须提供 retriever")
        _agent_instance = StudyAbroadAgent(retriever)
    return _agent_instance
