
from pathlib import Path

from src.ingestion.pdf_loader import extract_text_from_pdf
from src.ingestion.text_splitter import split_text


def process_pdf(
    pdf_path: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[dict]:

    pages = extract_text_from_pdf(pdf_path)

    all_chunks = []

    for page in pages:
        chunks = split_text(
            page["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk_number, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "source": page["source"],
                "page_number": page["page_number"],
                "chunk_number": chunk_number,
                "text": chunk
            })

    return all_chunks
