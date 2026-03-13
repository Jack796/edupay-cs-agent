"""
检索器：多查询扩展 + BM25/FAISS 混合检索 + Cross-Encoder 重排序
升级点：
  1. 移除 if_doc_answer / fast_sentence_similarity 前置拦截（由 Agent 决定是否调用）
  2. 新增 LLM 查询扩展（Multi-Query），提升召回率
  3. 混合检索底层已集成 BM25+FAISS RRF
  4. 保留 Cross-Encoder 精排
"""
from typing import List, TYPE_CHECKING, Any, Optional
from rag.reranker import get_reranker
from rag.vector_store import FAISSVectorStore

if TYPE_CHECKING:
    from rag.vector_store import SearchResult


class RAGRetriever:
    """
    三阶段检索器：查询扩展 → 混合召回 → 精排
    Stage 0 (可选): LLM 查询扩展 — 将用户问题改写为多个检索查询
    Stage 1: BM25 + FAISS 混合检索（RRF 融合，由 vector_store 完成）
    Stage 2: Cross-Encoder 重排序（精选最相关）
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        top_k: int = 15,
        top_n: int = 4,
        use_reranker: bool = True,
        llm=None,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.top_n = top_n
        self.use_reranker = use_reranker
        self._reranker = get_reranker() if use_reranker else None
        self._llm = llm

    def _expand_queries(self, query: str) -> List[str]:
        """
        LLM 查询扩展：将用户问题改写为 2-3 个不同角度的检索查询
        用于提升召回率（Multi-Query Retrieval）
        自动检测语言并生成对应语言的扩展查询
        """
        if not self._llm:
            return [query]
        try:
            from langchain_core.messages import HumanMessage
            # 检测查询语言
            has_chinese = any('\u4e00' <= c <= '\u9fff' for c in query)
            if has_chinese:
                prompt = (
                    "你是一个搜索查询优化器。将以下用户问题改写为 2-3 个不同的检索查询，"
                    "每行一个，不要编号，不要解释。查询应涵盖不同的关键词和角度。\n\n"
                    f"用户问题：{query}\n改写查询："
                )
            else:
                prompt = (
                    "You are a search query optimizer. Rewrite the following question into 2-3 "
                    "different search queries, one per line, no numbering, no explanation. "
                    "Queries should cover different keywords and angles. "
                    "Keep university/institution names EXACTLY as in the original question.\n\n"
                    f"Question: {query}\nRewritten queries:"
                )
            response = self._llm.invoke([HumanMessage(content=prompt)])
            lines = [ln.strip() for ln in response.content.strip().split("\n") if ln.strip()]
            # 原始查询始终保留
            expanded = [query] + [ln for ln in lines[:2] if ln != query]
            return expanded
        except Exception:
            return [query]

    def _extract_query_university(self, query: str) -> Optional[str]:
        """从查询中提取院校关键字（用于元数据过滤）"""
        query_lower = query.lower()
        uni_map = {
            "oxford": ["oxford", "牛津"],
            "cambridge": ["cambridge", "剑桥"],
            "melbourne": ["melbourne", "墨尔本"],
            "sydney": ["sydney", "悉尼"],
            "ucl": ["ucl", "伦敦大学学院"],
            "imperial": ["imperial", "帝国理工"],
            "anu": ["anu", "澳大利亚国立"],
            "monash": ["monash", "莫纳什"],
            "mit": ["mit", "麻省理工"],
            "stanford": ["stanford", "斯坦福"],
            "columbia": ["columbia", "哥伦比亚"],
            "toronto": ["toronto", "多伦多"],
            "ubc": ["ubc", "英属哥伦比亚"],
            "nus": ["nus", "新加坡国立"],
            "ntu": ["ntu", "南洋理工"],
            "hku": ["hku", "香港大学"],
            "nyu": ["nyu", "纽约大学"],
        }
        for uni, keywords in uni_map.items():
            if any(kw in query_lower for kw in keywords):
                return uni
        return None

    def retrieve(self, query: str) -> List[Any]:
        """
        执行三阶段检索
        
        Args:
            query: 用户查询文本
            
        Returns:
            精排后的 top_n 个检索结果
        """
        if self.vector_store.size == 0:
            return []

        # 院校实体提取
        target_uni = self._extract_query_university(query)
        metadata_filter = {"university": target_uni} if target_uni else None
        self._last_target_uni = target_uni
        self._last_fallback_used = False
        if target_uni:
            print(f"检测到院校查询：{target_uni}，将启用元数据过滤。")

        # Stage 0: 查询扩展
        queries = self._expand_queries(query)

        # Stage 1: 多查询混合检索（BM25 + FAISS RRF）
        all_candidates = {}
        for q in queries:
            results = self.vector_store.search(q, top_k=self.top_k, metadata_filter=metadata_filter)
            for r in results:
                doc_key = id(r.document)
                if doc_key not in all_candidates or r.score > all_candidates[doc_key].score:
                    all_candidates[doc_key] = r

        candidates = sorted(all_candidates.values(), key=lambda r: r.score, reverse=True)

        if not candidates:
            # 如果带过滤搜不到，落回无过滤搜索
            if target_uni:
                print(f"未找到 {target_uni} 的专属文档，尝试全库搜索...")
                self._last_fallback_used = True
                for q in queries:
                    results = self.vector_store.search(q, top_k=self.top_k)
                    for r in results:
                        doc_key = id(r.document)
                        if doc_key not in all_candidates or r.score > all_candidates[doc_key].score:
                            all_candidates[doc_key] = r
                candidates = sorted(all_candidates.values(), key=lambda r: r.score, reverse=True)

            if not candidates:
                return []

        # Stage 2: Cross-Encoder 重排序
        if self.use_reranker and self._reranker and len(candidates) > self.top_n:
            results = self._reranker.rerank(query, candidates, top_n=self.top_n)
        else:
            results = candidates[:self.top_n]

        return results

    def retrieve_as_context(self, query: str) -> str:
        """检索并格式化为 LLM 上下文文本，含院校匹配提示"""
        results = self.retrieve(query)
        if not results:
            return "知识库中暂未检索到与该问题相关的信息。请调用 enrich_knowledge_from_web 从网络搜索并获取相关资料。"

        # 检查院校匹配度：如果用户问的是 A 大学，但结果全是 B 大学的，提示 Agent
        target_uni = getattr(self, '_last_target_uni', None)
        fallback_used = getattr(self, '_last_fallback_used', False)
        mismatch_warning = ""
        if target_uni and fallback_used:
            result_unis = {r.document.metadata.get('university', 'general') for r in results}
            if target_uni not in result_unis:
                mismatch_warning = (
                    f"⚠ 注意：知识库中没有找到关于 {target_uni} 的专属文档，"
                    f"以下结果来自其他院校（{', '.join(result_unis)}），可能不适用。"
                    f"建议调用 enrich_knowledge_from_web 搜索 {target_uni} 的官方资料。\n\n"
                )

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.document.metadata.get("filename", "未知来源")
            institution = result.document.metadata.get("institution", "")
            uni_tag = result.document.metadata.get("university", "")
            source_label = f"{institution} - {source}" if institution else source
            if uni_tag and uni_tag != "general":
                source_label += f" [{uni_tag}]"
            context_parts.append(
                f"【参考资料 {i}】（来源：{source_label}，相关度：{result.score:.3f}）\n"
                f"{result.document.content}"
            )
        return mismatch_warning + "\n\n---\n\n".join(context_parts)

    def get_sources(self, query: str) -> List[dict]:
        """获取来源信息（用于前端展示引用），仅返回相关度合格的结果"""
        results = self.retrieve(query)
        return [
            {
                "rank": r.rank,
                "score": round(r.score, 4),
                "filename": r.document.metadata.get("filename", ""),
                "content_preview": r.document.content[:150] + "..."
                if len(r.document.content) > 150
                else r.document.content,
            }
            for r in results
        ]
