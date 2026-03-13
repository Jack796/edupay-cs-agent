from unstructured.partition.pdf import partition_pdf
import os

pdf_path = r"d:\agentcode\personal_agent\data\astrophoria-foundation-year-eligibility-guide-2026.pdf"

if os.path.exists(pdf_path):
    try:
        elements = partition_pdf(filename=pdf_path)
        print(f"Extracted {len(elements)} elements")
        for i, element in enumerate(elements[:5]):
            print(f"Element {i} ({type(element).__name__}): {str(element)[:100]}...")
    except Exception as e:
        print(f"Error partitioning PDF: {e}")
else:
    print(f"File not found: {pdf_path}")
