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


if __name__ == "__main__":
    pipeline = RagPipeline("data")
    results = pipeline.retrieve("machine learning", k=3)
    for score, meta in results:
        print(f"\n--- [{meta['title']}] (score: {score:.3f}) ---")
        print(meta['text'][:200])
