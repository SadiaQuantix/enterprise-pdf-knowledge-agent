
from pathlib import Path

import pymupdf


def extract_text_from_pdf(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from every page of a PDF.

    Returns:
        A list of dictionaries containing:
        - source: PDF filename
        - page_number: Page number (1-indexed)
        - text: Extracted page text
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []

    try:
        with pymupdf.open(pdf_path) as document:

            if document.is_encrypted:
                raise ValueError(
                    f"PDF is password-protected: {pdf_path.name}"
                )

            if len(document) == 0:
                raise ValueError("The PDF contains no pages.")

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()

                if text:
                    extracted_pages.append(
                        {
                            "source": pdf_path.name,
                            "page_number": page_number,
                            "text": text,
                        }
                    )

    except (FileNotFoundError, ValueError):
        raise

    except Exception as error:
        raise RuntimeError(
            f"Failed to process PDF '{pdf_path.name}': {error}"
        ) from error

    if not extracted_pages:
        raise ValueError(
            "No extractable text found. "
            "The PDF may contain scanned images and require OCR."
        )

    return extracted_pages
