
from src.ingestion.pipeline import process_pdf
from src.ingestion.embeddings import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore
from src.retrieval.retriever import Retriever
from src.generation.prompt import build_prompt
from src.generation.llm import LLMGenerator

import os
import json
import hashlib
import faiss
import numpy as np


class RAGPipeline:

    def __init__(self):

        self.embedding_model = EmbeddingModel()
        self.vector_store = FAISSVectorStore()

        self.store_directory = "data/vector_store"
        self.registry_path = os.path.join(
            self.store_directory,
            "ingested_files.json"
        )

        self.ingested_files = []

        index_path = os.path.join(
            self.store_directory,
            "index.faiss"
        )

        if os.path.exists(index_path):
            self.vector_store.load(self.store_directory)

        self._clean_existing_metadata()
        self._load_registry()

        self.retriever = Retriever(
            self.embedding_model,
            self.vector_store
        )

        self.llm = LLMGenerator()

    def _clean_existing_metadata(self):

        old_metadata = self.vector_store.metadata
        old_index = self.vector_store.index

        if not old_metadata:
            return

        unique_metadata = []
        unique_vectors = []
        seen = set()

        duplicates_found = False
        metadata_changed = False

        for i, original_item in enumerate(old_metadata):

            item = dict(original_item)

            nested = item.pop("metadata", {})

            if isinstance(nested, dict):
                for key, value in nested.items():
                    item.setdefault(key, value)

            if item != original_item:
                metadata_changed = True

            key = (
                item.get("source"),
                item.get("page_number"),
                item.get("chunk_number"),
                item.get("text")
            )

            if key in seen:
                duplicates_found = True
                continue

            seen.add(key)

            unique_metadata.append(item)
            unique_vectors.append(
                old_index.reconstruct(i)
            )

        if not duplicates_found and not metadata_changed:
            return

        if duplicates_found:

            new_index = faiss.IndexFlatIP(old_index.d)

            vectors = np.asarray(
                unique_vectors,
                dtype=np.float32
            )

            new_index.add(vectors)

            self.vector_store.index = new_index

        self.vector_store.metadata = unique_metadata

        self.vector_store.save(self.store_directory)

        if duplicates_found:
            print(
                "Duplicate chunks removed:",
                len(old_metadata) - len(unique_metadata)
            )

    def _load_registry(self):

        if os.path.isfile(self.registry_path):

            with open(
                self.registry_path,
                "r",
                encoding="utf-8"
            ) as file:

                self.ingested_files = json.load(file)

        else:

            existing_sources = set()

            for chunk in self.vector_store.metadata:

                source = chunk.get("source")

                if source:
                    existing_sources.add(
                        os.path.basename(source).lower()
                    )

            self.ingested_files = [
                {
                    "filename": source,
                    "sha256": None
                }
                for source in existing_sources
            ]

    def _save_registry(self):

        os.makedirs(
            self.store_directory,
            exist_ok=True
        )

        temp_path = self.registry_path + ".tmp"

        with open(
            temp_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.ingested_files,
                file,
                ensure_ascii=False,
                indent=4
            )

        os.replace(temp_path, self.registry_path)

    def _get_file_hash(self, pdf_path):

        sha256 = hashlib.sha256()

        with open(pdf_path, "rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                sha256.update(block)

        return sha256.hexdigest()

    def ingest_pdf(self, pdf_path):

        if not os.path.isfile(pdf_path):
            raise FileNotFoundError(
                f"PDF file not found: {pdf_path}"
            )

        filename = os.path.basename(pdf_path).lower()
        file_hash = self._get_file_hash(pdf_path)

        for record in self.ingested_files:

            if record.get("sha256") == file_hash:
                raise ValueError(
                    "This PDF has already been ingested."
                )

            if (
                record.get("sha256") is None
                and record.get("filename") == filename
            ):
                raise ValueError(
                    "This PDF appears to be already ingested "
                    "because its filename already exists."
                )

        chunks = process_pdf(pdf_path)

        if not chunks:
            raise ValueError(
                "No text could be extracted from the PDF."
            )

        prepared_chunks = []

        for chunk in chunks:

            prepared_chunk = dict(chunk)
            prepared_chunk["file_sha256"] = file_hash

            prepared_chunks.append(prepared_chunk)

        texts = [
            chunk["text"]
            for chunk in prepared_chunks
        ]

        embeddings = self.embedding_model.encode(texts)

        self.vector_store.add(
            embeddings,
            prepared_chunks
        )

        self.vector_store.save(self.store_directory)

        self.ingested_files.append({
            "filename": filename,
            "sha256": file_hash
        })

        self._save_registry()

        return len(prepared_chunks)

    def ask(
        self,
        question: str,
        top_k: int = 10,
        source: str = None
    ):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        retrieved_chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            source=source
        )

        if not retrieved_chunks:

            if source:
                return {
                    "question": question,
                    "answer": (
                        f"No relevant information found in {source}."
                    ),
                    "sources": []
                }

            return {
                "question": question,
                "answer": (
                    "The provided documents do not contain "
                    "this information."
                ),
                "sources": []
            }

        prompt = build_prompt(
            question,
            retrieved_chunks
        )

        answer = self.llm.generate(prompt)

        sources = [
            {
                "source": item["metadata"]["source"],
                "page": item["metadata"]["page_number"],
                "score": item["score"]
            }
            for item in retrieved_chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }
