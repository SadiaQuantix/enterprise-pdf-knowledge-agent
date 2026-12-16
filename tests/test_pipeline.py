
import pytest

from src.ingestion.pipeline import process_pdf


def test_pdf_pipeline():

    chunks = process_pdf(
        "data/raw/sample.pdf",
        chunk_size=200,
        chunk_overlap=40
    )

    assert isinstance(chunks, list)
    assert len(chunks) > 0

    for chunk in chunks:

        assert isinstance(chunk, dict)
        assert chunk["source"] == "sample.pdf"
        assert isinstance(chunk["page_number"], int)
        assert chunk["page_number"] >= 1
        assert isinstance(chunk["chunk_number"], int)
        assert chunk["chunk_number"] >= 1
        assert isinstance(chunk["text"], str)
        assert chunk["text"].strip()


def test_pdf_pipeline_preserves_page_metadata():

    chunks = process_pdf(
        "data/raw/second.pdf",
        chunk_size=200,
        chunk_overlap=40
    )

    assert len(chunks) > 0

    pages = {
        chunk["page_number"]
        for chunk in chunks
    }

    assert 1 in pages
    assert all(page >= 1 for page in pages)

    assert all(
        chunk["source"] == "second.pdf"
        for chunk in chunks
    )
