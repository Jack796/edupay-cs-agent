"""
FAISS 向量存储与检索模块
BM25 稀疏检索 + FAISS 稠密检索 → Reciprocal Rank Fusion (RRF) 混合排序
"""
import os
import re
import json
import pickle
import math
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from collections import Counter, defaultdict

import numpy as np

from rag.document_loader import Document
from rag.embedder import get_embedder


@dataclass
class SearchResult:
    """检索结果"""
    document: Document
    score: float
    rank: int


# ─── 轻量 BM25 实现 ──────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    """中英文混合分词：英文按空格，中文按 jieba（可用时）或字符级 unigram+bigram"""
    # 英文/数字单词
    en_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    # 中文部分
    cn_text = re.sub(r"[a-zA-Z0-9\s]", "", text)
    cn_tokens = []
    if cn_text:
        try:
            import jieba
            cn_tokens = list(jieba.cut(cn_text))
        except ImportError:
            # jieba 不可用：字级 unigram + bigram
            chars = [c for c in cn_text if '\u4e00' <= c <= '\u9fff']
            cn_tokens = chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return [t for t in en_tokens + cn_tokens if len(t.strip()) > 0]


class BM25Index:
    """BM25 稀疏检索索引"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_freqs: Dict[str, int] = Counter()   # 词 → 出现在多少文档中
        self._doc_token_counts: List[Dict[str, int]] = []  # 每个文档的词频
        self._doc_lengths: List[int] = []
        self._avg_dl: float = 0.0
        self._n_docs: int = 0

    def add(self, texts: List[str]):
        """增量添加文档到 BM25 索引"""
        for text in texts:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self._doc_token_counts.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in set(tokens):
                self._doc_freqs[term] += 1
        self._n_docs = len(self._doc_token_counts)
        self._avg_dl = sum(self._doc_lengths) / self._n_docs if self._n_docs else 1.0

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """返回 [(doc_index, bm25_score), ...] 按分数降序"""
        query_tokens = _tokenize(query)
        if not query_tokens or self._n_docs == 0:
            return []

        scores = np.zeros(self._n_docs, dtype=np.float64)
        for term in query_tokens:
            if term not in self._doc_freqs:
                continue
            df = self._doc_freqs[term]
            idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf_map in enumerate(self._doc_token_counts):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lengths[i]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self._avg_dl)
                scores[i] += idf * numerator / denominator

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)


# ─── 混合向量存储 ────────────────────────────────────────────

class FAISSVectorStore:
    """
    混合向量存储：BM25 稀疏 + FAISS 稠密 → RRF 融合
    - BM25 擅长精确关键词匹配（如 "Oxford tuition fee"）
    - FAISS 擅长语义相似度匹配（如 "学费怎么交" ↔ "tuition payment guide"）
    - RRF 将两路排名融合，兼顾关键词召回和语义召回
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self._index = None
        self._documents: List[Document] = []
        self._embedder = get_embedder()
        self._bm25 = BM25Index()

    def _build_index(self, embeddings: np.ndarray):
        """构建 FAISS 内积索引"""
        try:
            import faiss
        except ImportError:
            raise ImportError("请安装 faiss：pip install faiss-cpu")
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings.astype(np.float32))
        return index

    def add_documents(self, documents: List[Document]):
        """添加文档到向量库（FAISS + BM25 双写）"""
        if not documents:
            return

        texts = [doc.content for doc in documents]
        print(f"正在向量化 {len(texts)} 个文本块...")
        embeddings = self._embedder.embed(texts)

        if self._index is None:
            self._index = self._build_index(embeddings)
        else:
            self._index.add(embeddings.astype(np.float32))

        # BM25 索引同步构建
        self._bm25.add(texts)

        self._documents.extend(documents)
        print(f"✅ 向量库更新完成，当前共 {len(self._documents)} 个向量（BM25 同步）")

    def _faiss_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """FAISS 稠密检索，返回 [(doc_index, score), ...]"""
        actual_k = min(top_k, len(self._documents))
        query_embedding = self._embedder.embed_single(query).reshape(1, -1)
        scores, indices = self._index.search(query_embedding.astype(np.float32), actual_k)
        return [(int(idx), float(sc)) for idx, sc in zip(indices[0], scores[0]) if idx >= 0]

    @staticmethod
    def _rrf_fuse(
        ranked_lists: List[List[Tuple[int, float]]],
        k: int = 60,
        weights: Optional[List[float]] = None,
    ) -> List[Tuple[int, float]]:
        """
        Reciprocal Rank Fusion：将多路检索排名融合为统一排序
        RRF_score(d) = Σ weight_i / (k + rank_i(d))
        """
        if weights is None:
            weights = [1.0] * len(ranked_lists)
        fused: Dict[int, float] = defaultdict(float)
        for ranked, w in zip(ranked_lists, weights):
            for rank, (doc_idx, _score) in enumerate(ranked, start=1):
                fused[doc_idx] += w / (k + rank)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def search(
        self, query: str, top_k: int = 10, metadata_filter: Optional[dict] = None
    ) -> List[SearchResult]:
        """
        BM25 + FAISS 混合检索 → RRF 融合排序，支持元数据过滤

        流程：
          1. BM25 稀疏检索 top_k*3 候选
          2. FAISS 稠密检索 top_k*3 候选
          3. RRF 融合排名
          4. 应用元数据过滤
          5. 截取 top_k
        """
        if self._index is None or len(self._documents) == 0:
            return []

        expand_k = top_k * 3

        # 双路检索
        faiss_results = self._faiss_search(query, expand_k)
        bm25_results = self._bm25.search(query, expand_k)

        # RRF 融合 (FAISS 权重略高，因为语义匹配更泛化)
        fused = self._rrf_fuse(
            [faiss_results, bm25_results], k=60, weights=[1.0, 0.8]
        )

        # 应用元数据过滤 + 构建结果
        results = []
        for doc_idx, rrf_score in fused:
            if doc_idx < 0 or doc_idx >= len(self._documents):
                continue
            doc = self._documents[doc_idx]

            if metadata_filter:
                if not all(doc.metadata.get(k) == v for k, v in metadata_filter.items()):
                    continue

            results.append(SearchResult(document=doc, score=rrf_score, rank=len(results) + 1))
            if len(results) >= top_k:
                break

        return results

    # ── 纯向量搜索（供需要原始 cosine 分数的场景使用）────────────
    def vector_search(
        self, query: str, top_k: int = 10, metadata_filter: Optional[dict] = None
    ) -> List[SearchResult]:
        """仅 FAISS 向量检索（兼容旧接口）"""
        if self._index is None or len(self._documents) == 0:
            return []

        search_k = top_k * 5 if metadata_filter else top_k
        actual_k = min(search_k, len(self._documents))
        query_embedding = self._embedder.embed_single(query).reshape(1, -1)
        scores, indices = self._index.search(query_embedding.astype(np.float32), actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self._documents[idx]
            if metadata_filter:
                if not all(doc.metadata.get(k) == v for k, v in metadata_filter.items()):
                    continue
            results.append(SearchResult(document=doc, score=float(score), rank=len(results) + 1))
            if len(results) >= top_k:
                break
        return results

    def save(self, save_dir: str):
        """序列化向量库到磁盘（含 BM25 索引）"""
        import faiss
        os.makedirs(save_dir, exist_ok=True)

        faiss.write_index(self._index, os.path.join(save_dir, "index.faiss"))
        with open(os.path.join(save_dir, "documents.pkl"), "wb") as f:
            pickle.dump(self._documents, f)
        with open(os.path.join(save_dir, "bm25.pkl"), "wb") as f:
            pickle.dump(self._bm25, f)
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump({"embedding_dim": self.embedding_dim}, f)
        print(f"✅ 向量库已保存至：{save_dir}（含 BM25 索引）")

    @classmethod
    def load(cls, save_dir: str) -> "FAISSVectorStore":
        """从磁盘加载向量库（含 BM25 索引）"""
        import faiss
        with open(os.path.join(save_dir, "config.json")) as f:
            config = json.load(f)

        store = cls(embedding_dim=config["embedding_dim"])
        store._index = faiss.read_index(os.path.join(save_dir, "index.faiss"))
        with open(os.path.join(save_dir, "documents.pkl"), "rb") as f:
            store._documents = pickle.load(f)

        # 加载或重建 BM25 索引
        bm25_path = os.path.join(save_dir, "bm25.pkl")
        if os.path.exists(bm25_path):
            with open(bm25_path, "rb") as f:
                store._bm25 = pickle.load(f)
            print(f"✅ 向量库加载成功，共 {len(store._documents)} 个向量（BM25 索引已加载）")
        else:
            # 旧版向量库没有 BM25 索引，自动重建
            print(f"⚠ 未找到 BM25 索引，正在重建...")
            texts = [doc.content for doc in store._documents]
            store._bm25 = BM25Index()
            store._bm25.add(texts)
            print(f"✅ 向量库加载成功，共 {len(store._documents)} 个向量（BM25 索引已重建）")

        return store

    @property
    def size(self) -> int:
        return len(self._documents)
