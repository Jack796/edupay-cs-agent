"""
文档加载器：支持 Markdown、TXT、PDF 格式
"""
import os
from pathlib import Path
from typing import List
from dataclasses import dataclass


@dataclass
class Document:
    """文档数据结构"""
    content: str
    metadata: dict


def _extract_university(text: str, filename: str) -> str:
    """从文本或文件名中提取院校名称"""
    text_lower = (text + " " + filename).lower()
    
    # 定义院校关键字映射（与 retriever 保持一致）
    uni_map = {
        "oxford": ["oxford", "牛津", "ox.ac.uk"],
        "cambridge": ["cambridge", "剑桥", "cam.ac.uk"],
        "melbourne": ["melbourne", "墨尔本", "unimelb.edu.au"],
        "sydney": ["sydney", "悉尼", "sydney.edu.au"],
        "ucl": ["ucl", "伦敦大学学院", "ucl.ac.uk"],
        "imperial": ["imperial", "帝国理工", "imperial.ac.uk"],
        "anu": ["anu", "澳大利亚国立", "anu.edu.au"],
        "monash": ["monash", "莫纳什"],
        "mit": ["mit.edu", "麻省理工"],
        "stanford": ["stanford", "斯坦福"],
        "columbia": ["columbia.edu", "哥伦比亚大学"],
        "toronto": ["utoronto", "多伦多"],
        "ubc": ["ubc.ca", "英属哥伦比亚"],
        "nus": ["nus.edu.sg", "新加坡国立"],
        "ntu": ["ntu.edu.sg", "南洋理工"],
        "hku": ["hku.hk", "香港大学"],
        "nyu": ["nyu.edu", "纽约大学"],
    }
    
    # 优先检测特有项目名
    if "astrophoria" in text_lower:
        return "oxford"
    
    for uni, keywords in uni_map.items():
        if any(kw in text_lower for kw in keywords):
            return uni
            
    return "general"


def load_markdown(file_path: str) -> Document:
    """加载 Markdown 文件"""
    filename = Path(file_path).name
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return Document(
        content=content,
        metadata={
            "source": file_path,
            "filename": filename,
            "file_type": "markdown",
            "university": _extract_university(content, filename),
        },
    )


def load_txt(file_path: str) -> Document:
    """加载 TXT 文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    filename = Path(file_path).name
    return Document(
        content=content,
        metadata={
            "source": file_path,
            "filename": filename,
            "file_type": "txt",
            "university": _extract_university(content, filename),
        },
    )


def load_pdf(file_path: str) -> Document:
    """
    加载 PDF 文件：
    1. 优先使用 unstructured (结构化元素提取)
    2. 次选使用 docling (结构化 Markdown)
    3. 最后回退到 pypdf (纯文本)
    """
    import re

    filename = Path(file_path).name
    # ── 1. 尝试 unstructured ──────────────────────
    try:
        from unstructured.partition.pdf import partition_pdf
        print(f"    [unstructured] 正在解析：{filename}")
        elements = partition_pdf(filename=file_path, strategy="fast")
        
        md_parts = []
        for el in elements:
            el_type = type(el).__name__
            text = str(el).strip()
            if not text:
                continue
                
            if el_type == "Title":
                md_parts.append(f"# {text}")
            elif el_type == "Header":
                md_parts.append(f"## {text}")
            elif el_type == "ListItem":
                md_parts.append(f"- {text}")
            else:
                md_parts.append(text)
        
        content = "\n\n".join(md_parts)
        if len(content.strip()) > 100:
            print(f"    [unstructured] 成功提取 {len(content)} 字符")
            return Document(
                content=content,
                metadata={
                    "source": file_path,
                    "filename": filename,
                    "file_type": "pdf",
                    "extractor": "unstructured",
                    "university": _extract_university(content, filename),
                },
            )
    except Exception as e:
        print(f"    [unstructured] 失败: {e}")

    # ── 2. 尝试 docling（禁用 OCR 避免内存溢出）──
    docling_text = ""
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat

        pipeline_opts = PdfPipelineOptions()
        pipeline_opts.do_ocr = False
        pipeline_opts.do_table_structure = False

        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
        )
        result = converter.convert(source=file_path)
        raw_md = result.document.export_to_markdown()
        docling_text = re.sub(r'<!--.*?-->', '', raw_md, flags=re.DOTALL).strip()
    except Exception:
        pass

    if len(docling_text) > 100:
        print(f"    [docling] 成功提取 {len(docling_text)} 字符")
        return Document(
            content=docling_text,
            metadata={
                "source": file_path,
                "filename": filename,
                "file_type": "pdf",
                "extractor": "docling",
                "university": _extract_university(docling_text, filename),
            },
        )

    # ── 3. 回退到 pypdf ──────────────────────────
    print(f"    [pypdf] unstructured/docling 均不足，使用 pypdf 回退...")
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        content = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
        print(f"    [pypdf] 成功提取 {len(content)} 字符")
        return Document(
            content=content,
            metadata={
                "source": file_path,
                "filename": filename,
                "file_type": "pdf",
                "extractor": "pypdf",
                "university": _extract_university(content, filename),
            },
        )
    except Exception as e:
        raise RuntimeError(f"所有 PDF 解析器均失败：{file_path} - {e}")


def load_documents(data_dir: str) -> List[Document]:
    """
    加载目录下所有支持的文档
    支持格式：.md, .txt, .pdf
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")

    loaders = {
        ".md": load_markdown,
        ".txt": load_txt,
        ".pdf": load_pdf,
    }

    documents = []
    for file_path in sorted(data_path.iterdir()):
        suffix = file_path.suffix.lower()
        if suffix in loaders:
            try:
                doc = loaders[suffix](str(file_path))
                documents.append(doc)
                print(f"✅ 已加载：{file_path.name} ({len(doc.content)} 字)")
            except Exception as e:
                print(f"⚠️ 跳过 {file_path.name}：{e}")

    print(f"\n共加载 {len(documents)} 个文档")
    return documents
