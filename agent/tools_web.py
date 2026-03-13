"""
动态 RAG 增强工具 — 升级版：
  用户提问 → LLM 智能生成多路搜索查询 → Tavily 搜索 PDF + 网页
  → 下载 PDF / 提取网页内容 → 解析 → 切分 → 写入 FAISS+BM25 → Agent 用新数据回答

升级点：
  - LLM 驱动的查询生成（替代硬编码 Dork 模板）
  - Tavily 高级搜索（include_raw_content 提取网页正文）
  - PDF + 网页双通道内容获取
  - 去重（基于 URL hash 避免重复入库）
  - 更智能的院校/机构识别
"""

import os
import re
import time
import hashlib
import urllib.parse
from typing import List, Optional, Tuple
from dataclasses import dataclass

import requests
from langchain_core.tools import tool


# ─── 目标院校/机构域名库 ────────────────────────────────────────
INSTITUTION_DOMAINS = {
    # 澳大利亚
    "unimelb.edu.au": "墨尔本大学",
    "sydney.edu.au": "悉尼大学",
    "anu.edu.au": "澳大利亚国立大学",
    "uq.edu.au": "昆士兰大学",
    "monash.edu": "莫纳什大学",
    "unsw.edu.au": "新南威尔士大学",
    # 英国
    "ox.ac.uk": "牛津大学",
    "cam.ac.uk": "剑桥大学",
    "imperial.ac.uk": "帝国理工学院",
    "ucl.ac.uk": "伦敦大学学院",
    "ed.ac.uk": "爱丁堡大学",
    "manchester.ac.uk": "曼彻斯特大学",
    "kcl.ac.uk": "伦敦国王学院",
    # 美国
    "mit.edu": "麻省理工学院",
    "stanford.edu": "斯坦福大学",
    "columbia.edu": "哥伦比亚大学",
    "harvard.edu": "哈佛大学",
    "nyu.edu": "纽约大学",
    "cmu.edu": "卡内基梅隆大学",
    # 加拿大
    "utoronto.ca": "多伦多大学",
    "ubc.ca": "英属哥伦比亚大学",
    "mcgill.ca": "麦吉尔大学",
    # 新加坡 / 香港
    "nus.edu.sg": "新加坡国立大学",
    "ntu.edu.sg": "南洋理工大学",
    "hku.hk": "香港大学",
    "cuhk.edu.hk": "香港中文大学",
    # 中国金融/政策机构
    "safe.gov.cn": "国家外汇管理局",
    "pbc.gov.cn": "中国人民银行",
    "moe.gov.cn": "教育部",
    "icbc.com.cn": "工商银行",
    "boc.cn": "中国银行",
    "ccb.com": "建设银行",
}


@dataclass
class FetchedDoc:
    url: str
    filename: str
    local_path: str
    source_name: str
    text: str
    chunk_count: int = 0
    error: str = ""
    success: bool = True


# ─── LLM 智能查询生成 ──────────────────────────────────────────

_QUERY_GEN_PROMPT = """You are a search query generator. Based on the user's question, generate 3-5 high-quality search queries to find relevant official PDF files or authoritative web pages.

Rules:
1. One query per line, no numbering
2. Mix Chinese and English queries (English usually finds more official PDFs)
3. Add "filetype:pdf" suffix to search for PDF files
4. If the question involves a specific university, include its name or use "site:xxx.edu" 
5. If the question involves policies/regulations, search government websites
6. Queries should be specific and precise, not too broad
7. Keep institution/university names EXACTLY as mentioned in the question

Example —
User question: How to pay tuition fee for University of Melbourne?
Output:
Melbourne University tuition fee payment international students filetype:pdf
site:unimelb.edu.au international student payment methods guide
墨尔本大学 国际学生 学费缴纳 方式
Melbourne University how to pay tuition bank transfer filetype:pdf

User question: {question}
Output:
"""


def _llm_generate_queries(user_question: str, llm=None) -> List[str]:
    """用 LLM 智能生成搜索查询，失败时回退到规则生成"""
    if llm:
        try:
            from langchain_core.messages import HumanMessage
            prompt = _QUERY_GEN_PROMPT.format(question=user_question)
            response = llm.invoke([HumanMessage(content=prompt)])
            lines = [ln.strip() for ln in response.content.strip().split("\n") if ln.strip()]
            if lines:
                return lines[:5]
        except Exception as e:
            print(f"    ⚠ LLM 查询生成失败，回退规则模式: {e}")

    return _rule_generate_queries(user_question)


def _rule_generate_queries(user_question: str) -> List[str]:
    """规则兜底：基于关键词匹配生成查询"""
    q = user_question.lower()
    queries = []
    keywords = re.sub(r'[？?！!，,。.、\s]+', ' ', user_question).strip()
    keywords_short = ' '.join(keywords.split()[:6])

    involves_uni = any(kw in q for kw in ["大学", "学费", "tuition", "university", "学校", "offer", "录取", "入学", "留学"])
    involves_bank = any(kw in q for kw in ["银行", "电汇", "汇款", "swift", "wire", "bank"])
    involves_policy = any(kw in q for kw in ["政策", "规定", "外汇", "购汇", "限额", "法规"])
    involves_payment = any(kw in q for kw in ["支付", "缴费", "wise", "paypal", "手续费", "pay", "payment"])

    if involves_uni:
        queries.append(f"{keywords_short} tuition fee payment international students filetype:pdf")
        queries.append(f"{keywords_short} how to pay tuition guide")

    if involves_bank:
        queries.append(f"留学汇款 银行电汇 操作指南 filetype:pdf")
        queries.append(f"international wire transfer student guide filetype:pdf")

    if involves_policy:
        queries.append(f"个人购汇 留学 外汇管理 规定 filetype:pdf")

    if involves_payment:
        queries.append(f"{keywords_short} payment methods guide filetype:pdf")

    queries.append(f"{keywords_short} filetype:pdf")
    return queries[:5]


# ─── Tavily 高级搜索 ──────────────────────────────────────────

def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    """
    Tavily 高级搜索，返回结构化结果列表
    每个结果: {"url": str, "title": str, "content": str, "is_pdf": bool}
    """
    try:
        from tavily import TavilyClient
    except ImportError:
        raise ImportError("请安装: pip install tavily-python")

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        print("    ⚠ 缺少 TAVILY_API_KEY 环境变量")
        return []

    results_out = []
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_raw_content=True,
        )

        for item in response.get("results", []):
            url = item.get("url", "")
            is_pdf = url.lower().endswith(".pdf") or "pdf" in url.lower()
            results_out.append({
                "url": url,
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "raw_content": item.get("raw_content", ""),
                "is_pdf": is_pdf,
            })
    except Exception as e:
        print(f"    ⚠ Tavily 搜索失败: {e}")
    return results_out


# ─── 下载与解析 ────────────────────────────────────────────────

def _detect_institution(url: str) -> str:
    """从 URL 识别机构名称"""
    for domain, name in INSTITUTION_DOMAINS.items():
        if domain in url:
            return name
    try:
        netloc = urllib.parse.urlparse(url).netloc
        return netloc.replace("www.", "")
    except Exception:
        return "未知来源"


def _download_pdf(url: str, save_dir: str, timeout: int = 25) -> Tuple[bool, str, str]:
    """下载 PDF，返回 (success, local_path, error)"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,*/*",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            return False, "", f"非PDF文件 (Content-Type: {content_type[:60]})"

        os.makedirs(save_dir, exist_ok=True)
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        raw_name = os.path.basename(urllib.parse.urlparse(url).path) or "doc.pdf"
        raw_name = re.sub(r'[\\/:*?"<>|]', '_', raw_name)[:60]
        filename = f"{url_hash}_{raw_name}"
        if not filename.endswith(".pdf"):
            filename += ".pdf"

        local_path = os.path.join(save_dir, filename)
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                if chunk:
                    f.write(chunk)

        if os.path.getsize(local_path) < 1000:
            os.remove(local_path)
            return False, "", "文件过小，可能为空页或重定向页面"

        return True, local_path, ""

    except requests.exceptions.Timeout:
        return False, "", "下载超时"
    except requests.exceptions.HTTPError as e:
        return False, "", f"HTTP错误: {e.response.status_code}"
    except Exception as e:
        return False, "", str(e)[:80]


def _extract_pdf_text(pdf_path: str) -> str:
    """提取 PDF 文本（pypdf → unstructured → docling，优先轻量级解析器）"""
    # 1. pypdf — 最轻量、最快、零内存风险
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        content = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if len(content) > 200:
            print(f"    [pypdf] 成功提取 {len(content)} 字符")
            return content
    except Exception as e:
        print(f"    ⚠ PyPDF 解析失败: {e}")

    # 2. unstructured — fast 策略（纯文本提取，不走模型）
    try:
        from unstructured.partition.pdf import partition_pdf
        elements = partition_pdf(filename=pdf_path, strategy="fast")
        parts = []
        for el in elements:
            el_type = type(el).__name__
            text = str(el).strip()
            if not text:
                continue
            if el_type == "Title":
                parts.append(f"# {text}")
            elif el_type == "Header":
                parts.append(f"## {text}")
            elif el_type == "ListItem":
                parts.append(f"- {text}")
            else:
                parts.append(text)
        content = "\n\n".join(parts)
        if len(content) > 200:
            print(f"    [unstructured] 成功提取 {len(content)} 字符")
            return content
    except Exception as e:
        print(f"    ⚠ Unstructured 解析失败: {e}")

    # 3. docling — 重量级兜底（禁用 OCR 和表格识别）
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
        doc = converter.convert(source=pdf_path).document
        text = doc.export_to_markdown()
        if text and len(text) > 100:
            print(f"    [docling] 成功提取 {len(text)} 字符")
            return text
    except Exception as e:
        print(f"    ⚠ Docling 解析失败: {e}")

    return ""


def _clean_web_content(raw_content: str, title: str = "") -> str:
    """清洗 Tavily 返回的网页原始内容，去除导航/广告等噪音"""
    if not raw_content:
        return ""
    # 去除过短的内容
    if len(raw_content) < 200:
        return ""
    # 截取合理长度（避免超长网页耗尽 token）
    text = raw_content[:8000]
    # 基本清理
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{4,}', '  ', text)
    if title:
        text = f"# {title}\n\n{text}"
    return text.strip()


# ─── 主入库函数 ──────────────────────────────────────────────

def fetch_and_ingest(
    user_question: str,
    vector_store,
    save_dir: str,
    max_docs: int = 3,
    llm=None,
) -> List[FetchedDoc]:
    """
    根据用户问题，自动搜索 → 下载/提取 → 入库
    
    升级点：
    1. LLM 智能生成搜索查询
    2. PDF + 网页双通道获取
    3. URL 去重，避免重复入库
    """
    from rag.document_loader import Document
    from rag.text_splitter import RecursiveTextSplitter

    splitter = RecursiveTextSplitter(chunk_size=512, chunk_overlap=50)
    queries = _llm_generate_queries(user_question, llm=llm)
    fetched_docs: List[FetchedDoc] = []
    seen_urls: set = set()

    print(f"\n  🔍 生成 {len(queries)} 组搜索查询...")

    for query_text in queries:
        if len(fetched_docs) >= max_docs:
            break

        print(f"  → 搜索: {query_text[:60]}")
        search_results = _tavily_search(query_text, max_results=4)
        time.sleep(0.5)

        for item in search_results:
            if len(fetched_docs) >= max_docs:
                break

            url = item["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)

            institution = _detect_institution(url)
            text = ""
            local_path = ""
            filename = ""

            # ── 通道 1：PDF 下载 + 解析 ──
            if item["is_pdf"]:
                print(f"  ↓ 下载PDF: {url[:70]}...")
                ok, local_path, err = _download_pdf(url, save_dir)
                if ok:
                    text = _extract_pdf_text(local_path)
                    filename = os.path.basename(local_path)
                else:
                    print(f"    ✗ PDF下载失败: {err}")

            # ── 通道 2：网页内容提取（Tavily raw_content）──
            if not text or len(text) < 200:
                raw = item.get("raw_content", "") or item.get("content", "")
                web_text = _clean_web_content(raw, item.get("title", ""))
                if web_text and len(web_text) > 200:
                    text = web_text
                    filename = re.sub(r'[\\/:*?"<>|]', '_', item.get("title", "web_doc"))[:60] + ".txt"
                    local_path = "web_content"
                    print(f"  ⟳ 使用网页内容: {item.get('title', '')[:50]}...")

            if not text or len(text) < 200:
                print(f"    ✗ 无法获取有效内容: {url[:60]}")
                continue

            # 写入向量库
            doc = Document(
                content=text,
                metadata={
                    "source": url,
                    "filename": filename,
                    "institution": institution,
                    "file_type": "pdf" if item["is_pdf"] else "web",
                    "university": _detect_university_from_text(text, url),
                    "ingested_for": user_question[:100],
                },
            )
            chunks = splitter.split_documents([doc])
            vector_store.add_documents(chunks)

            fd = FetchedDoc(
                url=url,
                filename=filename,
                local_path=local_path,
                source_name=institution,
                text=text,
                chunk_count=len(chunks),
            )
            fetched_docs.append(fd)
            print(f"    ✓ 已入库: {institution}（{len(chunks)} 块）")

    return fetched_docs


def _detect_university_from_text(text: str, url: str) -> str:
    """从文本和 URL 中提取大学标识（用于元数据过滤）"""
    combined = (text[:2000] + " " + url).lower()
    uni_keywords = {
        "oxford": ["oxford", "牛津", "ox.ac.uk"],
        "cambridge": ["cambridge", "剑桥", "cam.ac.uk"],
        "melbourne": ["melbourne", "墨尔本", "unimelb.edu.au"],
        "sydney": ["sydney", "悉尼", "sydney.edu.au"],
        "ucl": ["ucl", "伦敦大学学院", "ucl.ac.uk"],
        "imperial": ["imperial", "帝国理工", "imperial.ac.uk"],
        "anu": ["anu", "澳大利亚国立", "anu.edu.au"],
        "mit": ["mit.edu", "麻省理工"],
        "stanford": ["stanford", "斯坦福"],
        "columbia": ["columbia.edu", "哥伦比亚大学"],
        "toronto": ["utoronto", "多伦多"],
        "ubc": ["ubc.ca", "英属哥伦比亚"],
        "nus": ["nus.edu.sg", "新加坡国立"],
        "ntu": ["ntu.edu.sg", "南洋理工"],
        "hku": ["hku.hk", "香港大学"],
        "monash": ["monash", "莫纳什"],
        "nyu": ["nyu.edu", "纽约大学"],
    }
    for uni, keywords in uni_keywords.items():
        if any(kw in combined for kw in keywords):
            return uni
    return "general"


# 保持旧函数签名兼容
def fetch_and_ingest_pdfs(user_question, vector_store, save_dir, max_docs=3):
    """兼容旧接口"""
    return fetch_and_ingest(user_question, vector_store, save_dir, max_docs)


# ─── LangChain Agent Tools ─────────────────────────────────────

def create_dynamic_rag_tool(vector_store, data_dir: str, llm=None):
    """
    工厂函数：创建「动态 RAG 增强」工具
    
    升级: 支持传入 LLM 用于智能查询生成
    """
    save_dir = os.path.join(data_dir, "_fetched_pdfs")

    @tool
    def enrich_knowledge_from_web(question: str) -> str:
        """
        根据用户问题，自动在网上搜索相关院校或机构的官方 PDF 文件和权威网页，
        下载后解析内容并实时写入知识库。

        适用场景：
        - 用户询问特定大学的学费、缴费政策、申请要求
        - 知识库中现有信息不足以回答用户问题
        - 需要获取最新的官方政策文件
        - 用户询问具体银行的留学汇款操作手册

        调用本工具后，请再次调用 knowledge_base_search 检索新入库的内容。

        Args:
            question: 用户问题原文（或关键意图描述）
        """
        print(f"\n[动态RAG] 开始为问题扩充知识库：{question[:60]}...")

        try:
            docs = fetch_and_ingest(
                user_question=question,
                vector_store=vector_store,
                save_dir=save_dir,
                max_docs=3,
                llm=llm,
            )
        except Exception as e:
            return f"知识库扩充失败：{e}\n建议直接根据已有知识回答。"

        if not docs:
            return (
                "联网搜索未找到可用的相关文件或网页内容。\n"
                "可能原因：目标网站需要登录、内容不公开、网络限制等。\n"
                "请根据你自身的知识直接回答用户问题，并建议用户访问院校官方网站查询。"
            )

        lines = [f"✅ 已从网络获取并入库 {len(docs)} 份资料：\n"]
        for d in docs:
            lines.append(
                f"• 【{d.source_name}】{d.filename}\n"
                f"  来源: {d.url[:80]}\n"
                f"  入库: {d.chunk_count} 个文本块\n"
                f"  内容预览: {d.text[:200].strip()}...\n"
            )
        lines.append("\n> 知识库已更新，现在请调用 knowledge_base_search 检索这些新内容。")
        return "\n".join(lines)

    return enrich_knowledge_from_web
