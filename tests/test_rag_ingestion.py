
import json
import numpy as np
import pytest
from unittest.mock import MagicMock

import faiss
import src.generation.rag_pipeline as rag_module
from src.generation.rag_pipeline import RAGPipeline


@pytest.fixture
def pipeline(tmp_path, monkeypatch):

    rag = RAGPipeline.__new__(RAGPipeline)

    rag.store_directory = str(tmp_path)
    rag.registry_path = str(tmp_path / "ingested_files.json")
    rag.ingested_files = []

    rag.embedding_model = MagicMock()
    rag.embedding_model.encode.return_value = np.array(
        [[0.1, 0.2, 0.3]],
        dtype=np.float32
    )

    rag.vector_store = MagicMock()

    monkeypatch.setattr(
        rag_module,
        "process_pdf",
        lambda path: [
            {
                "source": "test.pdf",
                "page_number": 1,
                "chunk_number": 1,
                "text": "Artificial intelligence is useful."
            }
        ]
    )

    return rag


def test_successful_pdf_ingestion(pipeline, tmp_path):

    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"sample pdf content")

    count = pipeline.ingest_pdf(str(pdf))

    assert count == 1

    pipeline.embedding_model.encode.assert_called_once()
    pipeline.vector_store.add.assert_called_once()
    pipeline.vector_store.save.assert_called_once()

    assert len(pipeline.ingested_files) == 1
    assert pipeline.ingested_files[0]["filename"] == "test.pdf"

    with open(pipeline.registry_path, encoding="utf-8") as file:
        registry = json.load(file)

    assert len(registry) == 1


def test_duplicate_pdf_rejected(pipeline, tmp_path):

    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"sample pdf content")

    file_hash = pipeline._get_file_hash(str(pdf))

    pipeline.ingested_files = [
        {
            "filename": "test.pdf",
            "sha256": file_hash
        }
    ]

    with pytest.raises(ValueError, match="already been ingested"):
        pipeline.ingest_pdf(str(pdf))


def test_legacy_duplicate_filename_rejected(pipeline, tmp_path):

    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"sample pdf content")

    pipeline.ingested_files = [
        {
            "filename": "test.pdf",
            "sha256": None
        }
    ]

    with pytest.raises(ValueError, match="filename already exists"):
        pipeline.ingest_pdf(str(pdf))


def test_empty_pdf_rejected(pipeline, tmp_path, monkeypatch):

    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"empty")

    monkeypatch.setattr(
        rag_module,
        "process_pdf",
        lambda path: []
    )

    with pytest.raises(ValueError, match="No text"):
        pipeline.ingest_pdf(str(pdf))


def test_missing_pdf_rejected(pipeline, tmp_path):

    missing_pdf = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        pipeline.ingest_pdf(str(missing_pdf))


def test_duplicate_metadata_cleanup(pipeline):

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(3)
    index.add(vectors)

    pipeline.vector_store.index = index
    pipeline.vector_store.metadata = [
        {
            "source": "AI.pdf",
            "page_number": 1,
            "chunk_number": 1,
            "text": "Artificial intelligence."
        },
        {
            "source": "AI.pdf",
            "page_number": 1,
            "chunk_number": 1,
            "text": "Artificial intelligence."
        },
        {
            "source": "ML.pdf",
            "page_number": 2,
            "chunk_number": 1,
            "text": "Machine learning."
        }
    ]

    pipeline._clean_existing_metadata()

    assert pipeline.vector_store.index.ntotal == 2
    assert len(pipeline.vector_store.metadata) == 2

    assert pipeline.vector_store.metadata[0]["source"] == "AI.pdf"
    assert pipeline.vector_store.metadata[1]["source"] == "ML.pdf"

    assert pipeline.vector_store.index.reconstruct(0).tolist() == [1.0, 0.0, 0.0]
    assert pipeline.vector_store.index.reconstruct(1).tolist() == [0.0, 1.0, 0.0]

    pipeline.vector_store.save.assert_called_once()


def test_nested_metadata_cleanup(pipeline):

    index = faiss.IndexFlatIP(3)
    index.add(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))

    pipeline.vector_store.index = index
    pipeline.vector_store.metadata = [
        {
            "metadata": {
                "source": "AI.pdf",
                "page_number": 2,
                "chunk_number": 1,
                "text": "AI metadata."
            }
        }
    ]

    pipeline._clean_existing_metadata()

    cleaned = pipeline.vector_store.metadata[0]

    assert cleaned["source"] == "AI.pdf"
    assert cleaned["page_number"] == 2
    assert cleaned["text"] == "AI metadata."


def test_existing_registry_loading(pipeline):

    records = [
        {
            "filename": "AI.pdf",
            "sha256": "abc123"
        }
    ]

    with open(pipeline.registry_path, "w", encoding="utf-8") as file:
        json.dump(records, file)

    pipeline._load_registry()

    assert pipeline.ingested_files == records


def test_legacy_registry_reconstruction(pipeline):

    pipeline.vector_store.metadata = [
        {"source": "AI.pdf"},
        {"source": "ML.pdf"},
        {"source": "AI.pdf"},
        {"source": None}
    ]

    pipeline._load_registry()

    filenames = {
        item["filename"]
        for item in pipeline.ingested_files
    }

    assert filenames == {"ai.pdf", "ml.pdf"}

    assert all(
        item["sha256"] is None
        for item in pipeline.ingested_files
    )
