"""
检索效果评估脚本
运行：python scripts/evaluate.py
"""
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever
from evaluation.eval_metrics import evaluate_retriever, EVAL_QUERIES

STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")


def main():
    print("=" * 60)
    print("📊 留学通 - 检索效果评估")
    print("=" * 60)

    if not os.path.exists(os.path.join(STORE_DIR, "index.faiss")):
        print("❌ 未找到向量库，请先运行：python scripts/ingest.py")
        sys.exit(1)

    # 加载向量库
    print("\n加载向量库...")
    vector_store = FAISSVectorStore.load(STORE_DIR)

    # 测试不同配置
    configs = [
        {"top_k": 10, "top_n": 3, "use_reranker": False, "name": "纯 FAISS（无重排序）"},
        {"top_k": 10, "top_n": 3, "use_reranker": True, "name": "FAISS + Cross-Encoder 重排序"},
    ]

    all_reports = {}
    for config in configs:
        print(f"\n\n{'#'*60}")
        print(f"配置：{config['name']}")
        print(f"{'#'*60}")
        retriever = RAGRetriever(
            vector_store,
            top_k=config["top_k"],
            top_n=config["top_n"],
            use_reranker=config["use_reranker"],
        )
        report = evaluate_retriever(retriever, EVAL_QUERIES, k=3)
        all_reports[config["name"]] = report

    # 对比输出
    print("\n\n" + "=" * 60)
    print("📈 配置对比")
    print("=" * 60)
    print(f"{'配置':<30} {'P@3':>8} {'R@3':>8} {'MRR':>8} {'F1':>8}")
    print("-" * 60)
    for name, report in all_reports.items():
        print(
            f"{name:<30} "
            f"{report.get('mean_precision_at_3', 0):>8.4f} "
            f"{report.get('mean_recall_at_3', 0):>8.4f} "
            f"{report['mrr']:>8.4f} "
            f"{report['f1']:>8.4f}"
        )

    # 保存报告
    report_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 评估报告已保存：{report_path}")


if __name__ == "__main__":
    main()
