
import faiss
import numpy as np
import os
import json


class FAISSVectorStore:

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata = []

    def add(self, embeddings, chunks: list[dict]):

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if vectors.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(vectors) != len(chunks):
            raise ValueError("Embeddings and chunks count must match.")

        if len(vectors) == 0:
            raise ValueError("Cannot add empty embeddings.")

        self.index.add(np.ascontiguousarray(vectors))
        self.metadata.extend(chunks)

    def search(self, query_embedding, top_k: int = 3):

        if self.index.ntotal == 0:
            raise ValueError("Vector store is empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(1, -1)

        if query.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch.")

        scores, indices = self.index.search(
            np.ascontiguousarray(query),
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            results.append({
                "score": float(score),
                "metadata": self.metadata[int(index)]
            })

        return results

    def save(self, directory: str):

        os.makedirs(directory, exist_ok=True)

        index_path = os.path.join(directory, "index.faiss")
        metadata_path = os.path.join(directory, "metadata.json")

        faiss.write_index(self.index, index_path)

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(
                self.metadata,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("Vector store saved successfully!")

    def load(self, directory: str):

        index_path = os.path.join(directory, "index.faiss")
        metadata_path = os.path.join(directory, "metadata.json")

        if not os.path.isfile(index_path):
            raise FileNotFoundError("FAISS index not found.")

        if not os.path.isfile(metadata_path):
            raise FileNotFoundError("Metadata file not found.")

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if self.index.d != self.dimension:
            raise ValueError("Loaded index dimension mismatch.")

        if self.index.ntotal != len(self.metadata):
            raise ValueError("Index and metadata count mismatch.")

        print("Vector store loaded successfully!")
