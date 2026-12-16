
from src.ingestion.embeddings import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore
from src.retrieval.retriever import Retriever


def test_retriever():

    model = EmbeddingModel()

    texts = [
        "Artificial intelligence helps computers learn.",
        "Machine learning uses data to make predictions.",
        "Pizza is a popular Italian food."
    ]

    chunks = [
        {"source": "AI.pdf", "page_number": 1, "text": texts[0]},
        {"source": "ML.pdf", "page_number": 2, "text": texts[1]},
        {"source": "Food.pdf", "page_number": 3, "text": texts[2]}
    ]

    embeddings = model.encode(texts)

    store = FAISSVectorStore(dimension=384)
    store.add(embeddings, chunks)

    retriever = Retriever(model, store)

    results = retriever.retrieve(
        "How do computers learn from data?",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["metadata"]["source"] in ["AI.pdf", "ML.pdf"]

    print("RETRIEVER TEST SUCCESSFUL")

    for result in results:
        print("Score:", round(result["score"], 4))
        print("Source:", result["metadata"]["source"])
        print("Text:", result["metadata"]["text"])


if __name__ == "__main__":
    test_retriever()
