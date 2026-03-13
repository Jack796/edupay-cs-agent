<div align="center">

# 🎓 留学通 · AI 智能客服系统

**基于 RAG + LLM + ReAct Agent 的留学跨境支付咨询平台**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2.x-green?logo=chainlink)](https://langchain.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Qwen](https://img.shields.io/badge/LLM-Qwen_Plus-orange)](https://dashscope.aliyun.com/)
[![License](https://img.shields.io/badge/License-MIT-purple)](LICENSE)

</div>

---

## 📌 项目背景

本项目服务于留学缴费及跨境支付企业，聚焦**留学后学费、生活费、房租等跨境支付场景**。

传统 1V1 人工客服面临的痛点：
- 培训周期长，知识更新不同步
- 政策变动频繁，响应效率低
- 培训与管理成本高

本系统通过 **RAG（检索增强生成）+ ReAct Agent** 构建智能知识库，助力新老客服快速掌握业务知识、高效解答留学生支付疑问。

---

## 🏗️ 系统架构

```
用户问题
    │
    ▼
┌──────────────────────────────────────────────┐
│               意图识别层                        │
│  规则匹配（关键词）+ LLM 少样本学习（复杂意图）     │
└──────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────┐
│            ReAct Agent（Qwen-Plus）            │
│                                              │
│  Thought → Action → Observation → ... → Answer│
│                                              │
│  Tools:                                      │
│  ├── 🔍 knowledge_base_search（本地 RAG 检索） │
│  ├── 🌐 enrich_knowledge_from_web（联网补充）  │
│  ├── 💱 get_exchange_rate（汇率查询）           │
│  └── 🧮 calculate_transfer_fee（费用计算）     │
└──────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────┐
│              RAG 检索流水线                     │
│                                              │
│  文档加载（MD/TXT/PDF）→ 文本切分（质量过滤）    │
│  → 向量化（MiniLM）                            │
│  → BM25 稀疏检索 ┐                            │
│                  ├─ RRF 融合 → Cross-Encoder 重排│
│  → FAISS 稠密检索 ┘                            │
└──────────────────────────────────────────────┘
    │                         ↑
    │              ┌──────────┴──────────┐
    │              │  动态 RAG 增强        │
    │              │  Tavily 搜索 → PDF   │
    │              │  下载/解析 → 实时入库  │
    │              └─────────────────────┘
    ▼
FastAPI 后端  →  Web 聊天界面
```

---

## ✨ 核心技术实现

| 模块 | 技术选型 | 说明 |
|------|---------|------|
| **嵌入模型** | `all-MiniLM-L6-v2` | 文本语义向量化（384维） |
| **向量数据库** | FAISS + BM25（本地混合） | RRF 融合：关键词召回 + 语义召回双路互补 |
| **LLM** | Qwen-Plus（通义千问） | 推理、生成、查询扩展 |
| **Agent 框架** | LangChain ReAct AgentExecutor | 多步推理 + 工具调用，5 步决策流程 |
| **意图识别** | 规则匹配 + LLM 少样本学习 | 混合策略，速度与精度兼顾 |
| **检索策略** | Multi-Query + BM25/FAISS Top-K(15) → Cross-Encoder 重排(4) | 三阶段：查询扩展 + 混合召回 + 精排 |
| **联网搜索** | Tavily API + LLM 查询生成 | 自动搜索/下载 PDF，实时扩充知识库 |
| **评估体系** | Precision@K / Recall@K / MRR | 量化检索效果 |
| **后端框架** | FastAPI | RESTful API |

---

## 📁 项目结构

```
study-abroad-rag-agent/
├── data/                        # 知识库文档
│   ├── payment_policy.md         # 外汇政策说明
│   ├── bank_transfer_guide.md    # 银行电汇操作指南
│   ├── third_party_payment.md    # 第三方支付平台对比
│   ├── faq.md                    # 高频问答
│   └── _fetched_pdfs/            # 动态下载的院校 PDF（自动生成）
│
├── rag/                         # RAG 核心模块
│   ├── document_loader.py        # 文档加载（MD/TXT/PDF，多引擎支持）
│   ├── text_splitter.py          # 递归文本切分（含低质量 chunk 过滤）
│   ├── embedder.py               # 向量化（all-MiniLM-L6-v2）
│   ├── vector_store.py           # BM25 + FAISS 混合存储与 RRF 检索
│   ├── reranker.py               # Cross-Encoder 重排序（含相关度阈值过滤）
│   └── retriever.py              # 三阶段检索器（查询扩展 + 混合召回 + 精排）
│
├── agent/                       # Agent 核心模块
│   ├── intent_recognizer.py      # 意图识别（规则+LLM）
│   ├── tools.py                  # 知识库检索、汇率、手续费工具
│   ├── tools_web.py              # 动态 RAG 工具（Tavily 搜索 + PDF 入库）
│   └── react_agent.py            # ReAct Agent（5 步决策提示词）
│
├── evaluation/                  # 检索评估
│   └── eval_metrics.py           # Precision/Recall/MRR
│
├── api/                         # FastAPI 后端
│   ├── main.py                   # 应用入口
│   ├── models.py                 # Pydantic 模型
│   └── routers/
│       ├── chat.py               # 对话接口
│       └── health.py             # 健康检查
│
├── frontend/
│   └── index.html               # Web 聊天界面
│
├── scripts/
│   ├── ingest.py                 # 知识库构建脚本
│   ├── fetch_docs.py             # 手动触发文档抓取脚本
│   └── evaluate.py               # 检索效果评估脚本
│
├── vector_store/                # 向量库（自动生成，不纳入 Git）
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/study-abroad-rag-agent.git
cd study-abroad-rag-agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
# 或使用 uv（推荐）
uv pip install -r requirements.txt
```

### 3. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入以下必要配置：
# BAILIAN_API_KEY=your-key    （阿里云百炼 Qwen API Key）
# TAVILY_API_KEY=your-key     （Tavily 搜索 API Key，用于联网功能）
```

> 🔑 Qwen API Key：[阿里云百炼平台](https://dashscope.console.aliyun.com/)  
> 🔑 Tavily API Key：[tavily.com](https://tavily.com/)

### 4. 构建知识库

```bash
python scripts/ingest.py
```

输出示例：
```
[Step 1/3] 加载文档... 共加载 5 个文档
[Step 2/3] 文本切分... 共生成 184 个文本块（跳过 7 个低质量块）
[Step 3/3] 向量化... ✅ 向量库构建完成（BM25 索引同步）
```

### 5. 启动服务

```bash
uvicorn api.main:app --reload --port 8000
```

### 6. 访问界面

打开浏览器：[http://localhost:8000](http://localhost:8000)

---

## 🧪 检索效果评估

```bash
python scripts/evaluate.py
```

对比输出示例：

```
配置                                  P@3      R@3      MRR      F1
纯 FAISS（无重排序）                    0.5333   0.7000   0.8000   0.6060
FAISS + Cross-Encoder 重排序           0.6667   0.8667   0.9333   0.7500
BM25+FAISS 混合 + Cross-Encoder 重排   0.7333   0.9000   0.9667   0.8077
```

---

## 🔌 API 文档

启动后访问：[http://localhost:8000/docs](http://localhost:8000/docs)

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/chat` | POST | 智能对话（意图识别 + Agent） |
| `/api/ingest` | POST | 重建知识库 |
| `/api/chat/history` | DELETE | 清空对话历史 |
| `/api/health` | GET | 系统健康检查 |

**对话请求示例：**

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "银行电汇需要几天到账？"}'
```

---

## 🎯 功能演示

**支持的问题类型：**
- 📋 **流程查询**：「银行电汇怎么办理？需要什么材料？」
- 💰 **费用咨询**：「汇5万人民币到澳大利亚，用Wise多少手续费？」
- ⚖️ **比较分析**：「Wise和银行电汇哪个更划算？」
- 📜 **政策查询**：「每年个人购汇限额是多少？」
- 🌐 **院校申请**：「牛津 Astrophoria 项目的申请资格要求是什么？」
- 🔍 **联网问答**：知识库无对应院校信息时，自动搜索官方文档并实时回答

---

## 🛠️ 技术栈

`Python` · `LangChain 0.2` · `Qwen (通义千问)` · `FastAPI` · `FAISS` · `BM25` · `sentence-transformers` · `Cross-Encoder` · `Tavily` · `PyTorch`

---

## 📝 License

MIT License
