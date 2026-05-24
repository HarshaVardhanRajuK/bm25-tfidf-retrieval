"""Write chunks and TF-IDF vectors to a file for inspection."""

from src.chunker import chunk_documents, read_documents
from src.vectorizer import TfidfVectorizer
import numpy as np

DATA_DIR = "data"
CHUNK_SIZE = 200
OVERLAP = 20
OUTPUT = "chunks_and_vectors_output.txt"

docs = read_documents(DATA_DIR)
chunks = chunk_documents(DATA_DIR, CHUNK_SIZE, OVERLAP)
texts = [c["text"] for c in chunks]

vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(texts)
vocab_words = sorted(vectorizer.vocabulary, key=vectorizer.vocabulary.get)

lines = []
lines.append("=" * 60)
lines.append("1. RAW DOCUMENTS")
lines.append("=" * 60)
for d in docs:
    words = d["text"].split()
    lines.append(f"\n{d['title']}.txt — {len(words)} words total")
    lines.append(f"  Preview: {d['text'][:200]}")

lines.append("\n\n" + "=" * 60)
lines.append("2. CHUNKS")
lines.append("=" * 60)
lines.append(f"Total chunks: {len(chunks)}\n")
for c in chunks:
    wc = len(c["text"].split())
    lines.append(f"Chunk {c['chunk_id']} | doc={c['doc_id']} ({c['title']}) | {wc} words")
    lines.append(f"Text: {c['text']}")
    lines.append("")

lines.append("=" * 60)
lines.append("3. VOCABULARY")
lines.append("=" * 60)
lines.append(f"Size: {len(vocab_words)} words")
lines.append(f"Words (first 20): {vocab_words[:20]}")
lines.append(f"Words (last 5):   {vocab_words[-5:]}")
lines.append("")

lines.append("=" * 60)
lines.append("4. TF-IDF MATRIX")
lines.append("=" * 60)
lines.append(f"Shape: {matrix.shape}  ({matrix.shape[0]} chunks × {matrix.shape[1]} vocab words)\n")

lines.append("Row for each chunk (non-zero entries):")
for i in range(matrix.shape[0]):
    row = matrix[i]
    nonzero = np.where(row > 0)[0]
    top = sorted(
        [(vocab_words[j], row[j]) for j in nonzero],
        key=lambda x: -x[1]
    )[:10]
    lines.append(f"\nChunk {i} ({chunks[i]['title']}) — {len(nonzero)} non-zero entries")
    for word, val in top:
        lines.append(f"  {word:20s} → {val:.4f}")
    full = {vocab_words[j]: float(round(row[j], 4)) for j in nonzero}
    lines.append(f"  Full row (sparse dict): {full}")

lines.append("\n" + "=" * 60)
lines.append("5. VECTOR AS RAW NP ARRAY (first chunk)")
lines.append("=" * 60)
lines.append(f"First chunk vector ({matrix.shape[1]} dimensions):")
lines.append(str(matrix[0].tolist()))

with open(OUTPUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Written to {OUTPUT}")
