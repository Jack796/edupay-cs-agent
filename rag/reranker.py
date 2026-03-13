"""
Cross-Encoder 重排序模块
对 Top-K 初检结果进行精排，提升检索精准度
对应简历：「Top-K初步检索+Cross-Encoder重排序的组合策略」
"""
from typing import List
from rag.vector_store import SearchResult


class CrossEncoderReranker:
    """
    Cross-Encoder 重排序器
    使用 cross-encoder/ms-marco-MiniLM-L-6-v2 对候选文档重新打分
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        print(f"重排序模型已配置：{model_name}")

    def _load_model(self):
        """懒加载 CrossEncoder 模型"""
        if self._model is None:
            try:
                from sentence_transformers.cross_encoder import CrossEncoder
                print(f"正在加载重排序模型：{self.model_name} ...")
                self._model = CrossEncoder(self.model_name, max_length=512)
                print("✅ 重排序模型加载成功")
            except ImportError:
                raise ImportError("请安装 sentence-transformers：pip install sentence-transformers")

    # Cross-Encoder 分数阈值：低于此值的结果视为不相关
    # ms-marco-MiniLM-L-6-v2 分数范围约 -10 ~ +10，负分基本不相关
    SCORE_THRESHOLD = -2.0

    def rerank(
        self, query: str, candidates: List[SearchResult], top_n: int = 3
    ) -> List[SearchResult]:
        """
        对候选文档进行 Cross-Encoder 重排序，过滤低相关度结果
        
        Args:
            query: 原始查询
            candidates: Top-K 初检结果
            top_n: 重排后返回的数量
            
        Returns:
            重新排序后的 top_n 个结果（仅包含分数高于阈值的）
        """
        if not candidates:
            return []

        self._load_model()

        # 构建 (query, document) 对
        sentence_pairs = [(query, c.document.content) for c in candidates]

        # Cross-Encoder 打分
        scores = self._model.predict(sentence_pairs, show_progress_bar=False)

        # 重新排序
        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # 返回 top_n，过滤低于阈值的结果
        results = []
        for rank, (candidate, score) in enumerate(reranked[:top_n]):
            if float(score) < self.SCORE_THRESHOLD:
                # 分数过低，后续更不可能高，直接截断
                break
            results.append(
                SearchResult(
                    document=candidate.document,
                    score=float(score),
                    rank=rank + 1,
                )
            )

        if not results and reranked:
            best_score = float(reranked[0][1])
            print(f"    ⚠ 重排序后所有结果分数过低（最高分: {best_score:.2f}），视为无相关文档")

        return results


_reranker_instance = None


def get_reranker() -> CrossEncoderReranker:
    """获取全局重排序器实例"""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = CrossEncoderReranker()
    return _reranker_instance
