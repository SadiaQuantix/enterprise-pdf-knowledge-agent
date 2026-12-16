
import numpy as np
import pytest

from src.retrieval.vector_store import FAISSVectorStore


@pytest.fixture
def sample_data():

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float32
    )

    chunks = [
        {
            "source": "AI.pdf",
            "page_number": 1,
            "text": "Artificial intelligence."
        },
        {
            "source": "ML.pdf",
            "page_number": 2,
            "text": "Machine learning."
        },
        {
            "source": "Food.pdf",
            "page_number": 3,
            "text": "Italian food."
        }
    ]

    return embeddings, chunks


def test_vector_store_search(sample_data):

    embeddings, chunks = sample_data

    store = FAISSVectorStore(dimension=3)
    store.add(embeddings, chunks)

    results = store.search(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["metadata"]["source"] == "AI.pdf"
    assert results[0]["score"] == pytest.approx(1.0)


def test_vector_store_persistence(sample_data, tmp_path):

    embeddings, chunks = sample_data

    store = FAISSVectorStore(dimension=3)
    store.add(embeddings, chunks)

    store.save(str(tmp_path))

    loaded_store = FAISSVectorStore(dimension=3)
    loaded_store.load(str(tmp_path))

    assert loaded_store.index.ntotal == 3
    assert len(loaded_store.metadata) == 3
    assert loaded_store.metadata == chunks

    results = loaded_store.search(
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        top_k=1
    )

    assert results[0]["metadata"]["source"] == "ML.pdf"


def test_vector_store_rejects_dimension_mismatch():

    store = FAISSVectorStore(dimension=3)

    embeddings = np.array(
        [[1.0, 0.0]],
        dtype=np.float32
    )

    chunks = [{"source": "AI.pdf"}]

    with pytest.raises(ValueError):
        store.add(embeddings, chunks)


def test_vector_store_rejects_mismatched_counts():

    store = FAISSVectorStore(dimension=3)

    embeddings = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32
    )

    chunks = []

    with pytest.raises(ValueError):
        store.add(embeddings, chunks)


def test_vector_store_rejects_empty_search():

    store = FAISSVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.search(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        )
