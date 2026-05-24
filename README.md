# bm25-tfidf-retrieval

Sparse retrieval from scratch — TF-IDF and BM25 built with NumPy. A personal project exploring how classic information retrieval works before moving to dense embeddings.

## Quick Start

```bash
python3 main.py                       # TF-IDF (default)
python3 main.py -m bm25               # BM25
python3 main.py -m bm25 --k1 1.2 --b 0.8  # Tune BM25 parameters
```

Index is built automatically on first run and cached.

## Project Structure

| File | What it does |
|---|---|
| `src/chunker.py` | Splits documents into overlapping word-based chunks |
| `src/vectorizer.py` | Builds vocabulary + IDF, transforms text to TF-IDF vectors |
| `src/vector_store.py` | L2-normalizes vectors, searches via cosine similarity (dot product) |
| `src/bm25.py` | BM25Vectorizer (raw TF matrix) + BM25Index (BM25 scoring formula) |
| `src/pipeline.py` | Orchestrates chunking → vectorization → indexing → retrieval |
| `main.py` | CLI entry point with `-m tfidf` / `-m bm25` flags |
| `debug_chunks_vectors.py` | Dumps full TF-IDF internals to text for inspection |
| `docs/from-tfidf-to-embeddings.md` | Personal learning doc tracing the evolution |

## Methods

- **TF-IDF** — `TfidfVectorizer` + `VectorStore` (cosine similarity)
- **BM25** — `BM25Vectorizer` + `BM25Index` (saturating TF, length normalization)

Both use the same tokenizer, vocabulary, and IDF computation.

## Dependencies

Only NumPy.

## What's Next

See `docs/from-tfidf-to-embeddings.md` — the next stage is swapping the sparse vectorizer for `sentence-transformers` to get dense, semantic embeddings.
