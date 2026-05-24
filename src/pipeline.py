"""Phase 4: Full Retrieval Pipeline

Connects chunking, vectorization, and retrieval into one workflow.
Supports TF-IDF and BM25 retrieval methods.
"""

import os

from src.chunker import chunk_documents
from src.vectorizer import TfidfVectorizer, tokenize
from src.vector_store import VectorStore
from src.bm25 import BM25Vectorizer, BM25Index


class RagPipeline:
    """
    End-to-end RAG pipeline.

    1. Reads and chunks all documents in data_dir
    2. Builds vectorizer + index for the chosen method
    3. Retrieves relevant chunks for a query

    Usage:
        pipeline = RagPipeline("data", method="tfidf")
        results = pipeline.retrieve("what is machine learning", k=3)
    """

    def __init__(
        self,
        data_dir: str,
        chunk_size: int = 200,
        overlap: int = 20,
        method: str = "tfidf",
    ):
        if method not in ("tfidf", "bm25"):
            raise ValueError(f"Unknown method: {method!r}. Use 'tfidf' or 'bm25'.")
        self.method = method

        chunks = chunk_documents(data_dir, chunk_size, overlap)
        texts = [c["text"] for c in chunks]
        self.metadata = [
            {"title": c["title"], "text": c["text"]} for c in chunks
        ]

        if method == "tfidf":
            self.vectorizer = TfidfVectorizer()
            vectors = self.vectorizer.fit_transform(texts)
            self.store = VectorStore()
            self.store.add(vectors, self.metadata)
        else:
            self.vectorizer = BM25Vectorizer()
            tf_matrix = self.vectorizer.fit_transform(texts)
            doc_lengths = np.array([len(tokenize(t)) for t in texts])
            self.bm25_index = BM25Index()
            self.bm25_index.add(
                tf_matrix, doc_lengths,
                self.vectorizer.idf, self.vectorizer.vocabulary,
                self.metadata,
            )

    def retrieve(
        self,
        query: str,
        k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple]:
        """
        Return top-k (score, metadata) relevant chunks for the query.

        k1 and b are only used when method='bm25'.
        """
        if self.method == "tfidf":
            query_vector = self.vectorizer.transform([query])
            return self.store.search(query_vector[0], k=k)
        else:
            return self.bm25_index.search(query, k=k, k1=k1, b=b)

    def save_index(self, path: str) -> None:
        """Save the fitted vectorizer and index to disk."""
        if self.method == "tfidf":
            self.vectorizer.save(f"{path}.tfidf.vectorizer")
            self.store.save(f"{path}.tfidf.store")
        else:
            self.vectorizer.save(f"{path}.bm25.vectorizer")
            self.bm25_index.save(f"{path}.bm25.index")

    @classmethod
    def load_index(
        cls,
        path: str,
        data_dir: str = "",
        chunk_size: int = 200,
        overlap: int = 20,
        method: str = "tfidf",
    ) -> "RagPipeline":
        """
        Load a previously saved index and return a ready pipeline.

        If the saved index does not exist, builds it from scratch.
        """
        if method == "tfidf":
            vec_path = f"{path}.tfidf.vectorizer"
            store_path = f"{path}.tfidf.store"
            if os.path.exists(vec_path) and os.path.exists(store_path):
                pipeline = cls.__new__(cls)
                pipeline.method = method
                pipeline.vectorizer = TfidfVectorizer.load(vec_path)
                pipeline.store = VectorStore.load(store_path)
                return pipeline
        else:
            vec_path = f"{path}.bm25.vectorizer"
            index_path = f"{path}.bm25.index"
            if os.path.exists(vec_path) and os.path.exists(index_path):
                pipeline = cls.__new__(cls)
                pipeline.method = method
                pipeline.vectorizer = BM25Vectorizer.load(vec_path)
                pipeline.bm25_index = BM25Index.load(index_path)
                return pipeline

        return cls(data_dir, chunk_size, overlap, method=method)


import numpy as np


if __name__ == "__main__":
    import sys

    method = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
    pipeline = RagPipeline("data", method=method)
    results = pipeline.retrieve("machine learning", k=3)
    print(f"Method: {method}")
    for score, meta in results:
        print(f"\n--- [{meta['title']}] (score: {score:.3f}) ---")
        print(meta['text'][:200])
