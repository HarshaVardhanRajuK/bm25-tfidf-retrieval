"""Phase 3: Vector Store & Cosine Similarity

Store vectors and find the closest ones to a query.
"""

import pickle

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize(vector: np.ndarray) -> np.ndarray:
    """Divide vector by its L2 norm. Returns zero vector if norm is 0."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return np.zeros_like(vector)
    return vector / norm


class VectorStore:
    """
    Store vectors with metadata and search by cosine similarity.

    Usage:
        store = VectorStore()
        store.add(vectors, metadata_list)
        results = store.search(query_vector, k=5)
    """

    def __init__(self):
        self.vectors = None    # 2D numpy array
        self.metadata = []     # list of dicts

    def add(self, vectors: np.ndarray, metadata_list: list[dict]) -> None:
        """Store vectors and corresponding metadata. Normalizes vectors."""
        normalized = np.apply_along_axis(normalize, 1, vectors)
        if self.vectors is None:
            self.vectors = normalized
        else:
            self.vectors = np.vstack([self.vectors, normalized])
        self.metadata.extend(metadata_list)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple]:
        """
        Return top-k (score, metadata) pairs sorted by relevance.
        Score is cosine similarity (0 to 1).
        """
        query_norm = normalize(query_vector)
        scores = np.dot(self.vectors, query_norm)
        top_indices = np.argsort(scores)[-k:][::-1]
        return [(float(scores[i]), self.metadata[i]) for i in top_indices]

    def save(self, path: str) -> None:
        """Persist the vector store to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """Load a vector store from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    vs = VectorStore()
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    meta = [{"id": i, "text": f"chunk {i}"} for i in range(3)]
    vs.add(vectors, meta)

    query = np.array([1.0, 0.5, 0.0])
    results = vs.search(query, k=2)
    for score, m in results:
        print(f'{m["text"]}: {score:.4f}')
