"""
检索效果评估模块
评估指标：召回率、精确率、MRR（平均倒数排名）
对应简历：「设计检索效果评估体系，以召回率、精确率、MRR为核心指标」
"""
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class EvalQuery:
    """单条评估查询"""
    query: str
    relevant_docs: List[str]        # 相关文档文件名（ground truth）
    expected_content: List[str] = field(default_factory=list)  # 期望包含的关键内容


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Precision@K：前K个结果中相关文档的比例
    
    Args:
        retrieved: 检索到的文档文件名列表（有序）
        relevant: 相关文档文件名集合
        k: 截断位置
        
    Returns:
        Precision@K 值 [0, 1]
    """
    if k == 0:
        return 0.0
    retrieved_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for doc in retrieved_k if doc in relevant_set)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Recall@K：前K个结果覆盖了多少相关文档
    
    Args:
        retrieved: 检索到的文档文件名列表（有序）
        relevant: 相关文档文件名集合
        k: 截断位置
        
    Returns:
        Recall@K 值 [0, 1]
    """
    if not relevant:
        return 0.0
    retrieved_k = set(retrieved[:k])
    relevant_set = set(relevant)
    hits = len(retrieved_k & relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """
    倒数排名（RR）：第一个相关文档所在位置的倒数
    
    Args:
        retrieved: 检索到的文档文件名列表（有序）
        relevant: 相关文档文件名集合
        
    Returns:
        RR 值 (0, 1]，若未命中则为 0
    """
    relevant_set = set(relevant)
    for rank, doc in enumerate(retrieved, 1):
        if doc in relevant_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: List[float]) -> float:
    """MRR：多个查询 RR 的均值"""
    if not results:
        return 0.0
    return sum(results) / len(results)


def evaluate_retriever(retriever, eval_queries: List[EvalQuery], k: int = 3) -> Dict:
    """
    对检索器进行全面评估
    
    Args:
        retriever: RAGRetriever 实例
        eval_queries: 评估查询集
        k: 截断位置
        
    Returns:
        包含各项指标的评估报告
    """
    precisions = []
    recalls = []
    rr_scores = []

    print(f"\n{'='*60}")
    print(f"开始检索效果评估（K={k}，共 {len(eval_queries)} 条查询）")
    print(f"{'='*60}")

    for i, eq in enumerate(eval_queries, 1):
        search_results = retriever.retrieve(eq.query)
        retrieved_filenames = [r.document.metadata.get("filename", "") for r in search_results]

        p_k = precision_at_k(retrieved_filenames, eq.relevant_docs, k)
        r_k = recall_at_k(retrieved_filenames, eq.relevant_docs, k)
        rr = reciprocal_rank(retrieved_filenames, eq.relevant_docs)

        precisions.append(p_k)
        recalls.append(r_k)
        rr_scores.append(rr)

        print(f"\n[{i}] 查询：{eq.query}")
        print(f"    检索结果：{retrieved_filenames[:k]}")
        print(f"    相关文档：{eq.relevant_docs}")
        print(f"    P@{k}={p_k:.3f} | R@{k}={r_k:.3f} | RR={rr:.3f}")

    avg_precision = sum(precisions) / len(precisions) if precisions else 0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0
    mrr = mean_reciprocal_rank(rr_scores)
    f1 = (2 * avg_precision * avg_recall / (avg_precision + avg_recall)
          if (avg_precision + avg_recall) > 0 else 0)

    report = {
        "num_queries": len(eval_queries),
        "k": k,
        f"mean_precision_at_{k}": round(avg_precision, 4),
        f"mean_recall_at_{k}": round(avg_recall, 4),
        "mrr": round(mrr, 4),
        "f1": round(f1, 4),
        "per_query_details": [
            {
                "query": eq.query,
                f"precision_at_{k}": round(p, 4),
                f"recall_at_{k}": round(r, 4),
                "rr": round(rr, 4),
            }
            for eq, p, r, rr in zip(eval_queries, precisions, recalls, rr_scores)
        ],
    }

    print(f"\n{'='*60}")
    print(f"评估结果汇总")
    print(f"{'='*60}")
    print(f"  Mean Precision@{k}: {avg_precision:.4f}")
    print(f"  Mean Recall@{k}:    {avg_recall:.4f}")
    print(f"  MRR:               {mrr:.4f}")
    print(f"  F1:                {f1:.4f}")
    print(f"{'='*60}\n")

    return report


# 预置评估查询集
EVAL_QUERIES = [
    EvalQuery(
        query="银行电汇需要哪些材料？",
        relevant_docs=["bank_transfer_guide.md"],
    ),
    EvalQuery(
        query="每年可以汇多少外汇出国？",
        relevant_docs=["payment_policy.md"],
    ),
    EvalQuery(
        query="Wise和银行电汇哪个手续费更低？",
        relevant_docs=["third_party_payment.md", "bank_transfer_guide.md"],
    ),
    EvalQuery(
        query="汇款打错账号怎么办？",
        relevant_docs=["faq.md"],
    ),
    EvalQuery(
        query="留学汇款到账需要几天？",
        relevant_docs=["bank_transfer_guide.md", "faq.md"],
    ),
]
