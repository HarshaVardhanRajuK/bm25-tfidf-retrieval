# From TF-IDF to Dense Retrieval — My Learning Journey

This document traces what I built and learned while making a search engine from scratch. It starts with simple word counting, adds smarter weighting (TF-IDF and BM25), and ends at the frontier: dense embeddings from transformer models.

---

## Phase 1: Chunking — Preparing the Text

Before any search can happen, documents need to be cut into manageable pieces. A document about Python might have a paragraph about syntax and another about libraries — a query for "syntax" should find just the syntax part.

**`src/chunker.py`** does this by splitting text on word boundaries with overlap:

```python
# chunker.py — core idea
words = text.split()
step = chunk_size - overlap
for i in range(0, len(words), step):
    chunk = words[i : i + chunk_size]
```

I use `chunk_size=200` words with `overlap=20` words. The overlap ensures that a sentence that straddles two chunks isn't lost entirely — it appears in both.

**Key parameters:**
- `chunk_size`: how big each chunk is (in words)
- `overlap`: how much adjacent chunks share (prevents cutting off context at boundaries)

---

## Phase 2: TF-IDF — The Classic Search Algorithm

### What is TF-IDF?

TF-IDF stands for **Term Frequency — Inverse Document Frequency**. It's the standard way classic search engines (pre-2015) ranked documents. It answers two questions:

1. **TF — Term Frequency:** How many times does the query word appear in this document? More = more relevant.
2. **IDF — Inverse Document Frequency:** How rare is this word across all documents? Rare words (like "Apollo") are more informative than common words (like "the"), so they get higher weight.

### How I Built It (`src/vectorizer.py`)

**Step 1 — Tokenize:** Lowercase the text, strip basic punctuation, split on whitespace.

```python
def tokenize(text: str) -> list[str]:
    for ch in ".,!?;:\"'()[]{}":
        text = text.replace(ch, " ")
    return text.lower().split()
```

**Step 2 — Build Vocabulary:** Collect every unique word across all chunks, sort them alphabetically, assign each an integer index. For my 3 documents I got 535 unique words.

```python
vocab = set()
for tokens in tokenized:
    vocab.update(tokens)
self.vocabulary = {word: i for i, word in enumerate(sorted(vocab))}
```

**Step 3 — Compute IDF:** For each word, count how many documents contain it (document frequency), then apply the smooth IDF formula:

```python
self.idf = np.log((1.0 + N) / (1.0 + df)) + 1.0
```

The `+1` in both numerator and denominator prevents division by zero. The extra `+ 1.0` at the end ensures IDF is never below 1.0 — even the most common word still gets at least baseline weight. This is scikit-learn's `smooth_idf=True` formula.

**Step 4 — Transform:** For each chunk, count raw term occurrences, then multiply by IDF:

```python
matrix[i] *= self.idf
```

Each chunk becomes a vector of length `vocab_size` (535) where most entries are zero — a **sparse vector**.

#### A Note on Terminology: Why These Are Not "Embeddings"

I've seen people call these "TF-IDF embeddings." They're not. In AI, the term **embeddings** specifically means vectors produced by a trained neural network (like Word2Vec or BERT) that capture hidden conceptual relationships. My TF-IDF vectors are just direct mathematical counts of physical words — there's no learned semantics, no hidden understanding. Calling them embeddings would confuse other developers. Stick to **TF-IDF vectors** or **sparse vectors**.

### How Search Works (`src/vector_store.py`)

1. Every TF-IDF vector is **L2-normalized** (divided by its length) so all vectors have unit length.
2. The query is also tokenized, TF-IDF-vectorized, and normalized.
3. **Cosine similarity** between query and each document is computed as a dot product (because unit vectors make cosine = dot product):

```python
scores = np.dot(self.vectors, query_norm)
top_indices = np.argsort(scores)[-k:][::-1]
```

Cosine similarity ranges from 0 (completely unrelated) to 1 (identical direction in vector space).

### What TF-IDF Gets Right

| Strength | Why |
|---|---|
| **Fast** | Pure numpy dot product — no neural network, no GPU needed |
| **Interpretable** | You can look at top words and understand exactly why a document ranked high |
| **No training** | Works immediately on any text corpus |
| **Exact match** | If someone searches for "Apollo 11", documents containing those exact words are guaranteed to rank high |
| **Sparse efficiency** | Even though vectors are 535-dim, most entries are zero, so they're memory-efficient |

### Where TF-IDF Falls Short

| Limitation | Example |
|---|---|
| **No synonym handling** | "car" and "automobile" share zero vector overlap even though they mean the same thing |
| **Bag of words** | "dog bites man" and "man bites dog" produce identical vectors |
| **Huge sparse vectors** | A real corpus has 100K+ vocabulary — vectors are 100K-dim and mostly zeros |
| **No subword knowledge** | "run", "runs", "running", "ran" are four completely separate words |
| **No context** | "bank" (river) and "bank" (money) look the same |
| **Out of vocabulary** | A word not seen during `fit()` is silently ignored at query time |

### Use Cases Where TF-IDF Is Still Good

- **Keyword search** on domain-specific corpora (legal documents, code comments)
- **Spam detection** where certain words are strong signals
- **News article recommendation** where exact topic terms matter
- **Baseline** for any information retrieval system — always implement TF-IDF first before trying fancier methods

---

## Phase 3: BM25 — TF-IDF but Smarter

I noticed that TF-IDF has a problem: if a word appears 10 times in one chunk, it gets 10x the weight. That's linear growth with no saturation. Also, longer chunks naturally have higher term frequencies just because they're longer.

**BM25** (Best Matching 25) fixes both with the formula:

```
score(D, Q) = sum over query terms of IDF(q) * tf(q,D) * (k1+1)
              / (tf(q,D) + k1 * (1 - b + b * |D| / avgdl))
```

Two new parameters:
- **`k1`** (default 1.5): Controls term frequency saturation. At `k1=0`, TF is ignored. As `k1 → ∞`, BM25 behaves like plain TF·IDF. Good default: 1.2–2.0.
- **`b`** (default 0.75): Controls length normalization. At `b=0`, document length doesn't matter. At `b=1`, it fully penalizes longer documents. Good default: 0.75.

**`src/bm25.py`** stores raw term frequencies (not TF·IDF) and applies the BM25 formula at search time:

```python
denom = tf_q + k1 * (1.0 - b + b * doc_len_ratio)
scores = np.sum(idf_q * tf_q * (k1 + 1.0) / denom, axis=1)
```

Both TF-IDF and BM25 are now available via `python3 main.py -m tfidf` and `python3 main.py -m bm25`.

---

## The Fundamental Limitation of Sparse Retrieval

Even with BM25's improvements, both approaches share the same root limitation: **they operate on exact word matches**. This is an inherent property of bag-of-words based methods.

A search for "machine learning" will never find a document that only says "artificial intelligence training" — even though a human would immediately say they're about the same topic. The vector for "machine learning" and the vector for "artificial intelligence training" have **zero cosine similarity** because they share no overlapping vocabulary.

This is the semantic gap.

---

## Next Stage: Sentence Transformers — Dense Embeddings

### What Are Dense Embeddings?

Instead of counting words, **dense embeddings** pass text through a transformer neural network (like BERT) and produce a fixed-size vector — typically 384 or 768 dimensions — where **every dimension is non-zero and packed with semantic meaning**.

Words with similar meanings end up close together in this vector space:

```
"car"     → [0.23, 0.87, 0.12, ..., 0.45]  (384 numbers)
"automobile" → [0.25, 0.85, 0.14, ..., 0.43]  (high cosine similarity ↑)
"python"  → [0.91, 0.02, 0.76, ..., 0.11]  (completely different →)
```

### TF-IDF Vectors vs. Dense Embeddings at a Glance

| Feature | TF-IDF Vectors | Dense Embeddings (Sentence Transformers) |
|---|---|---|
| **What they capture** | Exact word frequency and rarity | Semantic meaning, context, and intent |
| **Synonyms** | "car" and "automobile" are completely unrelated | "car" and "automobile" sit close together in space |
| **Array size** | Massive & sparse — equal to vocabulary size (535–100K+), mostly zeros | Fixed & dense — typically 384 or 768 numbers, packed with data |
| **Context awareness** | Ignores word order ("Bag of Words") — "dog bites man" = "man bites dog" | Highly sensitive to word order and sentence structure |
| **Training needed** | None — works immediately on any text | Requires pretrained transformer model (BERT, etc.) |
| **Speed** | Near-instant, CPU only | Slower, benefits from GPU |

### How a Sentence-Transformer Model Works

1. **Tokenize** text into subword tokens (WordPiece or BPE) — this handles "run", "runs", "running" naturally via shared subwords.
2. **Pass through transformer layers** — each token becomes a contextualized vector where "bank" in "river bank" and "bank" in "money bank" get different representations.
3. **Pool** the token vectors into a single sentence vector (mean pooling or CLS token).
4. **Normalize** to unit length.

Popular free models from `sentence-transformers`:
- **`all-MiniLM-L6-v2`** — 384 dimensions, 80 MB, fast, good for most tasks
- **`all-mpnet-base-v2`** — 768 dimensions, 420 MB, higher accuracy, slower
- **`BAAI/bge-base-en-v1.5`** — 768 dimensions, good for retrieval specifically

### How It Would Plug Into This Project

The beauty of the current architecture is that `VectorStore` is already model-agnostic. It stores vectors and does cosine similarity. To upgrade:

| Component | TF-IDF version | Dense version |
|---|---|---|
| Vectorizer | `TfidfVectorizer.fit_transform(texts)` | `SentenceTransformer.encode(texts)` |
| Vector size | vocabulary size (535) | fixed 384 or 768 |
| Sparsity | mostly zeros | fully dense |
| Storage | `VectorStore` (unchanged) | `VectorStore` (unchanged) |
| Search | `VectorStore.search()` (unchanged) | `VectorStore.search()` (unchanged) |

The only change would be in `RagPipeline` — swap the vectorizer:

```python
from sentence_transformers import SentenceTransformer

# Instead of TfidfVectorizer:
self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = self.encoder.encode(texts)  # Shape: (n_chunks, 384)

# Everything else stays the same
self.store = VectorStore()
self.store.add(vectors, self.metadata)
```

### What Dense Embeddings Solve

| TF-IDF Problem | How Dense Embeddings Fix It |
|---|---|
| No synonyms | "car" and "automobile" are close in embedding space |
| No context | "bank" gets different vectors based on surrounding words |
| Bag of words | Transformer sees word order — "man bites dog" ≠ "dog bites man" |
| OOV words | Subword tokenization handles unseen words |
| Sparse + huge vectors | Fixed 384 dims, fully dense, no wasted space |

### What You Lose

- **Speed:** TF-IDF is near-instant; transformers require a GPU or at least an optimized CPU path.
- **Interpretability:** You can't point to "which word" caused a match — the signal is distributed across all 384 dimensions.
- **Zero-shot control:** TF-IDF lets you tune exactly which words matter; dense embeddings are a black box.
- **Dependency size:** TF-IDF needs only numpy; sentence-transformers pulls in PyTorch (~800 MB).

### Hybrid Approaches (Best of Both)

Many production systems use a **two-stage** pipeline:
1. **First stage:** BM25 or TF-IDF for fast, high-recall retrieval (cheap to run on millions of docs)
2. **Second stage:** Cross-encoder (like `cross-encoder/ms-marco-MiniLM-L-6-v2`) that reranks the top ~100 results with deeper semantic understanding

This gives you the speed of sparse methods with the accuracy of dense methods.

---

## What I Learned

Building this from scratch taught me more than any library could:

1. **TF-IDF is elegant in its simplicity** — a log ratio and a count are enough to build a working search engine. It's been powering search since the 1970s for a reason.

2. **Limitations teach you what comes next** — by hitting the wall of "exact match only," the need for dense embeddings became obvious naturally, not as a buzzword.

3. **Architecture matters** — because I kept `VectorStore` separate from the vectorizer, adding BM25 was clean, and switching to sentence-transformers would be even cleaner.

4. **A good baseline beats no baseline** — TF-IDF found the right chunks for "machine learning" in my test corpus. Before adding complexity, measure whether the simple thing is good enough.

---

*Started: RAG Foundation project. Current: TF-IDF + BM25. Next: Dense embeddings.*
https://gemini.google.com/app/16525fb0f61bb442?hl=en-IN