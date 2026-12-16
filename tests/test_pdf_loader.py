
from pathlib import Path

from src.ingestion.pdf_loader import extract_text_from_pdf


def test_pdf_text_extraction():
    pdf_path = Path("data/raw/sample.pdf")

    pages = extract_text_from_pdf(pdf_path)

    assert len(pages) > 0
    assert pages[0]["source"] == "sample.pdf"
    assert pages[0]["page_number"] == 1
    assert len(pages[0]["text"]) > 0

    print("\nPDF LOADER TEST SUCCESSFUL")
    print("Pages extracted:", len(pages))
    print("Extracted text:", pages[0]["text"])


if __name__ == "__main__":
    test_pdf_text_extraction()
