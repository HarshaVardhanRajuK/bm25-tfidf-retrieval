"""Phase 4: Full Retrieval Pipeline

Connects chunking, vectorization, and vector store into one workflow.
"""

from src.chunker import chunk_documents
from src.vectorizer import TfidfVectorizer
from src.vector_store import VectorStore


class RagPipeline:
    """
    End-to-end RAG pipeline.

    1. Reads and chunks all documents in data_dir
    2. Builds TF-IDF vectors
    3. Indexes vectors for search
    4. Retrieves relevant chunks for a query

    Usage:
        pipeline = RagPipeline("data")
        results = pipeline.retrieve("what is machine learning", k=3)
    """

    def __init__(
        self, data_dir: str, chunk_size: int = 200, overlap: int = 20
    ):
        chunks = chunk_documents(data_dir, chunk_size, overlap)
        texts = [c["text"] for c in chunks]
        self.metadata = [
            {"title": c["title"], "text": c["text"]} for c in chunks
        ]
        self.vectorizer = TfidfVectorizer()
        vectors = self.vectorizer.fit_transform(texts)
        self.store = VectorStore()
        self.store.add(vectors, self.metadata)

    def retrieve(self, query: str, k: int = 5) -> list[tuple]:
        """
        Return top-k (score, metadata) relevant chunks for the query.
        """
        query_vector = self.vectorizer.transform([query])
        return self.store.search(query_vector[0], k=k)

    def save_index(self, path: str) -> None:
        """Save the fitted vectorizer and vector store to disk."""
        self.vectorizer.save(f"{path}.vectorizer")
        self.store.save(f"{path}.store")

    @classmethod
    def load_index(cls, path: str, data_dir: str = "",
                   chunk_size: int = 200,
                   overlap: int = 20) -> "RagPipeline":
        """
        Load a previously saved index and return a ready pipeline.

        If the saved index does not exist, builds it from scratch.
        """
        import os
        vec_path = f"{path}.vectorizer"
        store_path = f"{path}.store"
        if os.path.exists(vec_path) and os.path.exists(store_path):
            pipeline = cls.__new__(cls)
            pipeline.vectorizer = TfidfVectorizer.load(vec_path)
            pipeline.store = VectorStore.load(store_path)
            return pipeline
        return cls(data_dir, chunk_size, overlap)


if __name__ == "__main__":
    pipeline = RagPipeline("data")
    results = pipeline.retrieve("machine learning", k=3)
    for score, meta in results:
        print(f"\n--- [{meta['title']}] (score: {score:.3f}) ---")
        print(meta['text'][:200])
