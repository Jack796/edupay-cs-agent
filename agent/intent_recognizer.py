"""
意图识别模块：规则匹配 + LLM 少样本学习混合策略
对应简历：「采用"规则匹配+LLM少样本学习"混合策略，通过关键词规则快速识别简单意图，
复杂意图由LLM解析并输出意图分类（文档问答/流程指导/比较分析等）」
"""
import re
from enum import Enum
from typing import Tuple


class IntentType(str, Enum):
    DOCUMENT_QA = "文档问答"          # 知识库文档查询
    PROCESS_GUIDE = "流程指导"        # 操作步骤引导
    COMPARISON = "比较分析"           # 方案对比
    FEE_INQUIRY = "费用咨询"          # 手续费/金额查询
    POLICY_INQUIRY = "政策查询"       # 法规/政策查询
    GENERAL_CHAT = "通用对话"         # 闲聊/无关问题


# 意图识别规则：关键词 → 意图
INTENT_RULES = {
    IntentType.FEE_INQUIRY: [
        "手续费", "费率", "费用", "多少钱", "价格", "收费", "划算", "便宜", "贵不贵",
        "汇率", "兑换", "折算", "成本",
    ],
    IntentType.PROCESS_GUIDE: [
        "怎么办", "如何办理", "步骤", "流程", "怎么操作", "怎么汇", "怎么转",
        "需要什么材料", "需要什么证件", "怎么申请",
    ],
    IntentType.POLICY_INQUIRY: [
        "限额", "额度", "规定", "政策", "法规", "合法", "违法", "规定", "要求",
        "年度限额", "外汇管制", "购汇", "申报",
    ],
    IntentType.COMPARISON: [
        "对比", "比较", "区别", "哪个好", "哪种好", "哪个快", "优缺点", "推荐",
        "还是", "选择", "哪个划算", "vs",
    ],
}

# LLM 少样本示例（Few-shot examples）
FEW_SHOT_EXAMPLES = """以下是一些意图分类示例：

用户：银行电汇要多少手续费？ → 费用咨询
用户：电汇流程是什么？ → 流程指导
用户：Wise和银行电汇哪个好？ → 比较分析
用户：我每年可以汇多少钱出去？ → 政策查询
用户：为什么我的收款账户还没到账？ → 文档问答
用户：你好 → 通用对话
"""


def rule_based_intent(query: str) -> Tuple[IntentType, float]:
    """
    基于关键词规则的意图识别（快速通道）
    
    Returns:
        (意图类型, 置信度)
    """
    query_lower = query.lower()
    scores = {}

    for intent, keywords in INTENT_RULES.items():
        matched = sum(1 for kw in keywords if kw in query_lower)
        if matched > 0:
            scores[intent] = matched / len(keywords)

    if not scores:
        return IntentType.DOCUMENT_QA, 0.4  # 默认文档问答

    best_intent = max(scores, key=scores.get)
    confidence = min(scores[best_intent] * 10, 0.95)  # 规则置信度上限 0.95
    return best_intent, confidence


def llm_based_intent(query: str, llm_client) -> Tuple[IntentType, float]:
    """
    基于 LLM 少样本学习的意图识别（精确通道）
    用于规则置信度不足时的补充识别
    """
    prompt = f"""{FEW_SHOT_EXAMPLES}
请分析以下用户问题，并输出最匹配的意图类型（只输出意图类型名称，如"文档问答"、"流程指导"等）：

用户：{query} → """

    try:
        from langchain_core.messages import HumanMessage
        response = llm_client.invoke([HumanMessage(content=prompt)])
        intent_text = response.content.strip()

        # 解析 LLM 返回的意图
        for intent in IntentType:
            if intent.value in intent_text:
                return intent, 0.9
    except Exception as e:
        print(f"LLM 意图识别失败：{e}")

    return IntentType.DOCUMENT_QA, 0.5


class IntentRecognizer:
    """
    混合意图识别器
    策略：规则匹配置信度 ≥ 0.6 直接返回；否则调用 LLM 精确识别
    """

    RULE_CONFIDENCE_THRESHOLD = 0.6

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def recognize(self, query: str) -> Tuple[IntentType, float, str]:
        """
        识别用户意图
        
        Returns:
            (意图类型, 置信度, 识别方式)
        """
        # 先尝试规则匹配（快速）
        rule_intent, rule_confidence = rule_based_intent(query)

        if rule_confidence >= self.RULE_CONFIDENCE_THRESHOLD:
            return rule_intent, rule_confidence, "rule"

        # 规则置信度不足，使用 LLM 精确识别
        if self.llm_client:
            llm_intent, llm_confidence = llm_based_intent(query, self.llm_client)
            return llm_intent, llm_confidence, "llm"

        # 无 LLM 时回退到规则结果
        return rule_intent, rule_confidence, "rule_fallback"
