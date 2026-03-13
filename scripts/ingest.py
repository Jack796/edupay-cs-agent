"""
知识库构建脚本（离线处理）
运行：python scripts/ingest.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.document_loader import load_documents
from rag.text_splitter import RecursiveTextSplitter
from rag.vector_store import FAISSVectorStore

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")


def main():
    print("=" * 60)
    print("📚 留学通 - 知识库构建脚本")
    print("=" * 60)

    # 1. 加载文档
    print("\n[Step 1/3] 加载文档...")
    documents = load_documents(DATA_DIR)

    # 2. 文本切分
    print("\n[Step 2/3] 文本切分...")
    splitter = RecursiveTextSplitter(chunk_size=512, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # 3. 向量化 + 构建索引
    print("\n[Step 3/3] 向量化并构建 FAISS 索引...")
    vector_store = FAISSVectorStore()
    vector_store.add_documents(chunks)

    # 保存
    vector_store.save(STORE_DIR)

    print("\n" + "=" * 60)
    print(f"✅ 知识库构建完成！")
    print(f"   文档数量：{len(documents)}")
    print(f"   文本块数量：{len(chunks)}")
    print(f"   向量维度：384")
    print(f"   存储路径：{STORE_DIR}")
    print("=" * 60)
    print("\n下一步：启动服务")
    print("  uvicorn api.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
