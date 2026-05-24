"""BM25 retrieval — saturating term frequency with length normalization."""

import pickle

import numpy as np

from src.vectorizer import tokenize


class BM25Vectorizer:
    """
    Build vocabulary, IDF weights, and raw term-frequency matrix.

    Shares the same tokenization and IDF computation as TfidfVectorizer
    but preserves raw term frequencies (without IDF applied) so BM25Index
    can apply the BM25 scoring formula during search.
    """

    def __init__(self):
        self.vocabulary = {}
        self.idf = None
        self._fitted = False

    def fit(self, chunks: list[str]) -> None:
        """Build vocabulary and compute IDF weights from chunk texts."""
        tokenized = [tokenize(chunk) for chunk in chunks]
        vocab = set()
        for tokens in tokenized:
            vocab.update(tokens)
        self.vocabulary = {word: i for i, word in enumerate(sorted(vocab))}
        vocab_size = len(self.vocabulary)
        N = len(chunks)
        df = np.zeros(vocab_size, dtype=float)
        for tokens in tokenized:
            seen = set(tokens)
            for word in seen:
                if word in self.vocabulary:
                    df[self.vocabulary[word]] += 1.0
        self.idf = np.log((1.0 + N) / (1.0 + df)) + 1.0
        self._fitted = True

    def transform(self, chunks: list[str]) -> np.ndarray:
        """
        Return raw term-frequency matrix. Shape: (len(chunks), vocab_size).

        Unlike TfidfVectorizer.transform, this does NOT multiply by IDF.
        The caller (BM25Index) will apply the BM25 formula at search time.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit before transform")
        vocab_size = len(self.vocabulary)
        matrix = np.zeros((len(chunks), vocab_size), dtype=float)
        for i, chunk in enumerate(chunks):
            for word in tokenize(chunk):
                idx = self.vocabulary.get(word)
                if idx is not None:
                    matrix[i, idx] += 1.0
        return matrix

    def fit_transform(self, chunks: list[str]) -> np.ndarray:
        """Fit then transform. Returns the raw term-frequency matrix."""
        self.fit(chunks)
        return self.transform(chunks)

    def save(self, path: str) -> None:
        """Persist the fitted vectorizer to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "BM25Vectorizer":
        """Load a fitted vectorizer from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


class BM25Index:
    """
    BM25 retrieval index.

    Stores raw term frequencies, document lengths, and IDF weights.
    Scores documents with the BM25 formula at search time.

    Usage:
        index = BM25Index()
        index.add(tf_matrix, doc_lengths, idf, vocabulary, metadata_list)
        results = index.search("machine learning", k=3, k1=1.5, b=0.75)
    """

    def __init__(self):
        self.tf_matrix = None
        self.doc_lengths = None
        self.avgdl = 0.0
        self.idf = None
        self.vocabulary = None
        self.metadata = []

    def add(
        self,
        tf_matrix: np.ndarray,
        doc_lengths: np.ndarray,
        idf: np.ndarray,
        vocabulary: dict[str, int],
        metadata_list: list[dict],
    ) -> None:
        """
        Store BM25 index data.

        Parameters
        ----------
        tf_matrix : (n_docs, vocab_size) raw term-frequency counts.
        doc_lengths : (n_docs,) word count per document.
        idf : (vocab_size,) precomputed IDF weights.
        vocabulary : word -> column index.
        metadata_list : list of dicts parallel to tf_matrix rows.
        """
        self.tf_matrix = tf_matrix
        self.doc_lengths = doc_lengths
        self.avgdl = float(np.mean(doc_lengths))
        self.idf = idf
        self.vocabulary = vocabulary
        self.metadata = list(metadata_list)

    def search(
        self,
        query: str,
        k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple]:
        """
        Return top-k (score, metadata) pairs using the BM25 formula.

        score(D, Q) = sum_{q in Q} IDF(q) * tf(q,D) * (k1+1)
                      / (tf(q,D) + k1 * (1 - b + b * |D| / avgdl))
        """
        query_tokens = tokenize(query)
        query_indices = []
        for token in query_tokens:
            idx = self.vocabulary.get(token)
            if idx is not None:
                query_indices.append(idx)

        if not query_indices:
            return []

        idxs = np.array(query_indices)
        tf_q = self.tf_matrix[:, idxs]
        idf_q = self.idf[idxs]

        doc_len_ratio = self.doc_lengths[:, np.newaxis] / self.avgdl
        denom = tf_q + k1 * (1.0 - b + b * doc_len_ratio)
        scores = np.sum(idf_q * tf_q * (k1 + 1.0) / denom, axis=1)

        top_indices = np.argsort(scores)[-k:][::-1]
        return [(float(scores[i]), self.metadata[i]) for i in top_indices]

    def save(self, path: str) -> None:
        """Persist the BM25 index to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        """Load a BM25 index from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    from src.chunker import chunk_documents

    chunks = chunk_documents("data", chunk_size=200, overlap=20)
    texts = [c["text"] for c in chunks]

    vec = BM25Vectorizer()
    tf_matrix = vec.fit_transform(texts)

    doc_lengths = np.array([len(tokenize(t)) for t in texts])
    metadata = [{"title": c["title"], "text": c["text"]} for c in chunks]

    index = BM25Index()
    index.add(tf_matrix, doc_lengths, vec.idf, vec.vocabulary, metadata)

    results = index.search("machine learning", k=3)
    for score, m in results:
        print(f"  [{m['title']}] {score:.4f}  —  {m['text'][:60]}...")
