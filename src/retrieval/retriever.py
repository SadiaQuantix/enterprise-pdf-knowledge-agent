
import os

from src.ingestion.embeddings import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore


class Retriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FAISSVectorStore
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 10,
        min_score: float = 0.20,
        source: str = None
    ):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1.")

        if source is not None and not source.strip():
            raise ValueError("Source cannot be empty.")

        query_embedding = self.embedding_model.encode(
            [question.strip()]
        )

        # Search the complete index when a specific PDF is requested.
        search_k = (
            self.vector_store.index.ntotal
            if source is not None
            else top_k
        )

        results = self.vector_store.search(
            query_embedding,
            top_k=search_k
        )

        filtered_results = []

        for result in results:

            metadata = result["metadata"]

            if result["score"] < min_score:
                continue

            if source is not None:

                actual_source = os.path.basename(
                    metadata.get("source", "")
                )

                if actual_source.casefold() != source.strip().casefold():
                    continue

            filtered_results.append(result)

        return filtered_results[:top_k]
