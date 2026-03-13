"""
Extended test: save extracted text and show stats
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PDF_PATH = r"data\astrophoria-foundation-year-eligibility-guide-2026.pdf"

# Try docling first
print("[1] Testing docling extraction...")
docling_text = ""
try:
    from docling.document_converter import DocumentConverter
    converter = DocumentConverter()
    result = converter.convert(source=PDF_PATH)
    docling_text = result.document.export_to_markdown()
    # Strip image tags to see real text
    import re
    text_only = re.sub(r'<!--.*?-->', '', docling_text, flags=re.DOTALL).strip()
    print(f"  Docling total chars: {len(docling_text)}")
    print(f"  Docling text-only chars (no image tags): {len(text_only)}")
    print("  === First 800 chars of text ===")
    print(text_only[:800])
except Exception as e:
    print(f"  Docling error: {e}")

# Also try pypdf as comparison
print("\n[2] Testing pypdf extraction...")
try:
    from pypdf import PdfReader
    reader = PdfReader(PDF_PATH)
    pypdf_text = "\n".join(p.extract_text() or "" for p in reader.pages)
    print(f"  pypdf total chars: {len(pypdf_text)}, pages: {len(reader.pages)}")
    print("  === First 800 chars ===")
    print(pypdf_text[:800])
except Exception as e:
    print(f"  pypdf error: {e}")
