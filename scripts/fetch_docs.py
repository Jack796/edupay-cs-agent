"""
联网搜索并下载留学政策 PDF 脚本（Tavily 搜索引擎）
运行：python scripts/fetch_docs.py

支持以下搜索场景：
  - 国家外汇管理局政策（safe.gov.cn）
  - 教育部留学相关通知（moe.gov.cn）
  - 中国人民银行相关规定（pbc.gov.cn）
  - 全网自定义 PDF 搜索
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools_web import fetch_and_ingest, _extract_pdf_text

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
FETCH_DIR = os.path.join(DATA_DIR, "_fetched")
STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")


# ─── 预设搜索场景 ──────────────────────────────────────────────

PRESET_QUERIES = [
    {
        "name": "国家外汇管理局 - 个人购汇政策",
        "query": "个人购汇 留学 规定",
        "site": "safe.gov.cn",
    },
    {
        "name": "教育部 - 自费出国留学政策",
        "query": "自费出国留学 政策",
        "site": "moe.gov.cn",
    },
    {
        "name": "中国人民银行 - 跨境支付规定",
        "query": "跨境支付 个人 汇款",
        "site": "pbc.gov.cn",
    },
    {
        "name": "全网 - 留学汇款最新规定",
        "query": "留学汇款 外汇政策 2024 PDF",
        "site": "",
    },
]


def auto_ingest_to_kb(pdf_paths: list, store_dir: str):
    """将下载的 PDF 自动解析并注入向量库"""
    try:
        from rag.vector_store import FAISSVectorStore
        from rag.document_loader import Document
        from rag.text_splitter import RecursiveTextSplitter

        if os.path.exists(os.path.join(store_dir, "index.faiss")):
            print("\n📥 正在将新文档注入已有知识库...")
            vector_store = FAISSVectorStore.load(store_dir)
        else:
            print("\n📥 创建新知识库...")
            vector_store = FAISSVectorStore()

        splitter = RecursiveTextSplitter(chunk_size=512, chunk_overlap=50)
        total_chunks = 0

        for pdf_path in pdf_paths:
            text = _extract_pdf_text(pdf_path)
            if text and len(text) > 100:
                doc = Document(
                    content=text,
                    metadata={
                        "source": pdf_path,
                        "filename": os.path.basename(pdf_path),
                        "file_type": "pdf",
                    },
                )
                chunks = splitter.split_documents([doc])
                vector_store.add_documents(chunks)
                total_chunks += len(chunks)

        vector_store.save(store_dir)
        print(f"✅ 知识库更新完成，共新增 {total_chunks} 个向量块")
        return total_chunks

    except Exception as e:
        print(f"❌ 知识库更新失败：{e}")
        return 0


def main():
    parser = argparse.ArgumentParser(description="留学政策 PDF 搜索下载工具（Google Dorking）")
    parser.add_argument("--query", "-q", type=str, help="自定义搜索关键词")
    parser.add_argument("--site", "-s", type=str, default="", help="限定网站（如 safe.gov.cn）")
    parser.add_argument("--preset", "-p", action="store_true", help="运行所有预设搜索场景")
    parser.add_argument("--max", "-n", type=int, default=3, help="每个场景最大下载数量")
    parser.add_argument("--no-ingest", action="store_true", help="下载后不自动更新知识库")
    args = parser.parse_args()

    print("=" * 65)
    print("🔍 留学政策 PDF 搜索下载工具（Tavily 搜索引擎）")
    print("=" * 65)

    os.makedirs(FETCH_DIR, exist_ok=True)

    # 加载或创建向量库
    from rag.vector_store import FAISSVectorStore
    if os.path.exists(os.path.join(STORE_DIR, "index.faiss")):
        vector_store = FAISSVectorStore.load(STORE_DIR)
    else:
        vector_store = FAISSVectorStore()

    all_docs = []

    def _run_search(question: str, max_docs: int):
        docs = fetch_and_ingest(
            user_question=question,
            vector_store=vector_store,
            save_dir=FETCH_DIR,
            max_docs=max_docs,
        )
        return docs

    if args.query:
        print(f"\n▶ 自定义搜索：{args.query}")
        all_docs.extend(_run_search(args.query, args.max))

    elif args.preset:
        for scenario in PRESET_QUERIES:
            print(f"\n{'─'*65}")
            print(f"▶ {scenario['name']}")
            question = scenario["query"]
            if scenario.get("site"):
                question += f" site:{scenario['site']}"
            all_docs.extend(_run_search(question, args.max))

    else:
        print("\n未指定参数，进入交互模式")
        print("可选预设场景：")
        for i, s in enumerate(PRESET_QUERIES, 1):
            print(f"  [{i}] {s['name']}")
        print("  [0] 自定义搜索")
        
        choice = input("\n请选择 (0-4): ").strip()
        
        if choice == "0":
            query = input("输入搜索关键词：").strip()
            all_docs.extend(_run_search(query, args.max))
        elif choice.isdigit() and 1 <= int(choice) <= len(PRESET_QUERIES):
            scenario = PRESET_QUERIES[int(choice) - 1]
            print(f"\n▶ {scenario['name']}")
            question = scenario["query"]
            if scenario.get("site"):
                question += f" site:{scenario['site']}"
            all_docs.extend(_run_search(question, args.max))
        else:
            print("无效选择，退出")
            return

    # 汇总并保存
    print(f"\n{'='*65}")
    print(f"📊 搜索汇总：成功入库 {len(all_docs)} 份文档")
    total_chunks = sum(d.chunk_count for d in all_docs)
    print(f"   总文本块数：{total_chunks}")

    if all_docs and not args.no_ingest:
        vector_store.save(STORE_DIR)
        print(f"✅ 知识库已保存至 {STORE_DIR}")
        print("\n💡 重启服务后即可使用新知识：")
        print("   uvicorn api.main:app --reload --port 8000")
    elif not all_docs:
        print("⚠ 未找到可入库的文档")

    print("=" * 65)


if __name__ == "__main__":
    main()
