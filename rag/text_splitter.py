"""
文本切分模块：对文档进行结构化切分，保持语义完整性
"""
from typing import List
from rag.document_loader import Document


class RecursiveTextSplitter:
    """
    递归字符文本切分器
    优先按段落切分，保持语义完整性
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # 分隔符优先级：段落 > 换行 > 句子 > 字符
        self.separators = ["\n\n", "\n", "。", "！", "？", "；", " ", ""]

    def _split_by_separator(self, text: str, separator: str) -> List[str]:
        """使用指定分隔符切分文本"""
        if separator:
            parts = text.split(separator)
            return [p + separator for p in parts[:-1]] + [parts[-1]]
        else:
            return list(text)

    def _merge_chunks(self, splits: List[str]) -> List[str]:
        """合并小块，直到接近 chunk_size，并保持 overlap"""
        chunks = []
        current_chunk = ""

        for split in splits:
            if len(current_chunk) + len(split) <= self.chunk_size:
                current_chunk += split
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # overlap 处理
                overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + split

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def split_text(self, text: str) -> List[str]:
        """切分文本为 chunks"""
        # 尝试使用 RAG_total 项目中的按 "问题：" 进行拆分逻辑
        if "问题：" in text:
            # 按问答对分割文档
            qa_pairs = text.strip().split("问题：")[1:]  # 去掉开头的空字符串
            final_chunks = []
            for pair in qa_pairs:
                chunk = "问题：" + pair.strip()
                if chunk:
                    final_chunks.append(chunk)

            if final_chunks:
                return final_chunks
                
        # 对于 Docling 提取的 Markdown，尝试按标题级别 (#, ##, ###) 进行粗切分
        markdown_separators = ["\n# ", "\n## ", "\n### "]
        for sep in markdown_separators:
            if sep in text:
                parts = text.split(sep)
                md_chunks = [parts[0]] + [sep.strip() + " " + p for p in parts[1:]]
                
                final_splits = []
                for split in md_chunks:
                    if len(split) > self.chunk_size:
                        # 块太大，调用原有基于标点/长度的基础切分
                        final_splits.extend(self._split_base(split))
                    else:
                        final_splits.append(split)
                        
                chunks = self._merge_chunks(final_splits)
                if len(chunks) > 1 or len(text) <= self.chunk_size:
                    return [c for c in chunks if c.strip()]

        return self._split_base(text)

    def _split_base(self, text: str) -> List[str]:
        """基础的基于标点和长度的递归切分"""
        # 尝试用不同分隔符切分
        for separator in self.separators:
            splits = self._split_by_separator(text, separator)
            # 检查是否有超大块需要继续切分
            final_splits = []
            for split in splits:
                if len(split) > self.chunk_size:
                    # 递归切分
                    next_sep_idx = self.separators.index(separator) + 1
                    if next_sep_idx < len(self.separators):
                        sub_splitter = RecursiveTextSplitter(
                            self.chunk_size, self.chunk_overlap
                        )
                        sub_splitter.separators = self.separators[next_sep_idx:]
                        final_splits.extend(sub_splitter.split_text(split))
                    else:
                        final_splits.append(split)
                else:
                    final_splits.append(split)

            chunks = self._merge_chunks(final_splits)
            if len(chunks) > 1 or len(text) <= self.chunk_size:
                return [c for c in chunks if c.strip()]

        return [text.strip()] if text.strip() else []

    @staticmethod
    def _is_useful_chunk(text: str, min_alpha_ratio: float = 0.3, min_length: int = 30) -> bool:
        """判断 chunk 是否有实质内容（过滤目录页、纯符号/数字噪音）"""
        if len(text) < min_length:
            return False
        alpha_chars = sum(1 for c in text if c.isalpha() or '\u4e00' <= c <= '\u9fff')
        return alpha_chars / max(len(text), 1) >= min_alpha_ratio

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """切分文档列表，保留元数据，过滤低质量 chunk"""
        all_chunks = []
        skipped = 0
        for doc in documents:
            chunks = self.split_text(doc.content)
            for i, chunk in enumerate(chunks):
                if not self._is_useful_chunk(chunk):
                    skipped += 1
                    continue
                all_chunks.append(
                    Document(
                        content=chunk,
                        metadata={
                            **doc.metadata,
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                        },
                    )
                )
        if skipped:
            print(f"文档切分完成：{len(documents)} 篇文档 → {len(all_chunks)} 个文本块（跳过 {skipped} 个低质量块）")
        else:
            print(f"文档切分完成：{len(documents)} 篇文档 → {len(all_chunks)} 个文本块")
        return all_chunks
