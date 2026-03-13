"""
文本向量化模块：使用 sentence-transformers/all-MiniLM-L6-v2
"""
from typing import List
import numpy as np


class TextEmbedder:
    """
    文本嵌入模型封装
    默认使用 sentence-transformers/all-MiniLM-L6-v2（与简历技术栈一致）
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        print(f"嵌入模型已配置：{model_name}（首次使用时加载）")

    def _load_model(self):
        """懒加载模型"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"正在加载嵌入模型：{self.model_name} ...")
                self._model = SentenceTransformer(self.model_name)
                print("✅ 嵌入模型加载成功")
            except ImportError:
                raise ImportError(
                    "请安装 sentence-transformers：pip install sentence-transformers"
                )

    def embed(self, texts: List[str]) -> np.ndarray:
        """
        将文本列表转换为向量矩阵
        
        Args:
            texts: 文本列表
            
        Returns:
            shape (n, 384) 的 numpy 向量矩阵
        """
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=len(texts) > 50,
            normalize_embeddings=True,  # L2归一化，提升余弦相似度计算效率
            convert_to_numpy=True,
        )
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """将单个文本转换为向量"""
        return self.embed([text])[0]

    @property
    def dimension(self) -> int:
        """向量维度"""
        return 384  # all-MiniLM-L6-v2 输出维度


# 全局单例，避免重复加载模型
_embedder_instance = None


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> TextEmbedder:
    """获取全局嵌入器实例"""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = TextEmbedder(model_name)
    return _embedder_instance
