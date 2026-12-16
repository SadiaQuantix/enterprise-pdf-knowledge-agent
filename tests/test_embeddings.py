from src.ingestion.embeddings import EmbeddingModel


def test_embeddings():
    model = EmbeddingModel()

    texts = [
        "Artificial intelligence helps computers learn.",
        "Machine learning uses data to make predictions.",
        "I like eating pizza."
    ]

    embeddings = model.encode(texts)

    assert embeddings.shape == (3, 384)

    similarity = embeddings @ embeddings.T

    print("EMBEDDINGS TEST SUCCESSFUL")
    print("Shape:", embeddings.shape)
    print("Vector dimension:", embeddings.shape[1])
    print("Similarity matrix:\n", similarity)


if __name__ == "__main__":
    test_embeddings()