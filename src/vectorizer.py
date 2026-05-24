"""Phase 2: Bag-of-Words / TF-IDF from Scratch

Build a vocabulary from chunks, create TF-IDF vectors using only numpy.
"""

import pickle

import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase, strip basic punctuation, split on whitespace."""
    for ch in ".,!?;:\"'()[]{}":
        text = text.replace(ch, " ")
    return text.lower().split()


class TfidfVectorizer:
    """
    Convert text chunks into TF-IDF vectors.

    Usage:
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(chunks)  # returns (n_chunks, n_vocab) array
    """

    def __init__(self):
        self.vocabulary = {}    # word -> index
        self.idf = None         # array of IDF values
        self._fitted = False

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase, strip basic punctuation, split on whitespace."""
        return tokenize(text)

    def fit(self, chunks: list[str]) -> None:
        """Build vocabulary and compute IDF weights from chunk texts."""
        tokenized = [self._tokenize(chunk) for chunk in chunks]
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
        """Convert chunk texts to TF-IDF matrix. Shape: (len(chunks), vocab_size)."""
        if not self._fitted:
            raise RuntimeError("Must call fit before transform")
        vocab_size = len(self.vocabulary)
        matrix = np.zeros((len(chunks), vocab_size), dtype=float)
        for i, chunk in enumerate(chunks):
            for word in self._tokenize(chunk):
                idx = self.vocabulary.get(word)
                if idx is not None:
                    matrix[i, idx] += 1.0
            matrix[i] *= self.idf
        return matrix

    def fit_transform(self, chunks: list[str]) -> np.ndarray:
        """Fit then transform. Returns the TF-IDF matrix."""
        self.fit(chunks)
        return self.transform(chunks)

    def save(self, path: str) -> None:
        """Persist the fitted vectorizer to disk."""
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "TfidfVectorizer":
        """Load a fitted vectorizer from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    from src.chunker import chunk_documents

    chunks = chunk_documents("data", chunk_size=100, overlap=20)
    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts)

    print(f"Matrix shape: {matrix.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary)}")
    print(f"First 10 words: {list(vectorizer.vocabulary.keys())[:10]}")
