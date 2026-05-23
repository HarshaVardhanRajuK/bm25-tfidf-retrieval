"""Phase 1: Text Chunking

Read documents from a directory and split them into overlapping chunks.
"""

from pathlib import Path


def read_documents(data_dir: str) -> list[dict]:
    """
    Read all .txt files from data_dir and return a list of dicts.
    Each dict: {"id": int, "title": str, "text": str}
    """
    txt_files = sorted(Path(data_dir).glob("*.txt"))
    docs = []
    for doc_id, path in enumerate(txt_files):
        text = path.read_text(encoding="utf-8").strip()
        docs.append({"id": doc_id, "title": path.stem, "text": text})
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping chunks of `chunk_size` words.
    Each chunk overlaps with the previous by `overlap` words.
    Splits on word boundaries (never cuts a word).
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [text]

    overlap = min(overlap, chunk_size - 1)
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        segment = words[i : i + chunk_size]
        chunks.append(" ".join(segment))
    return chunks


def chunk_documents(
    data_dir: str, chunk_size: int = 200, overlap: int = 20
) -> list[dict]:
    """
    Read all documents and chunk them.
    Returns list of chunk dicts:
    {"chunk_id": int, "doc_id": int, "title": str, "text": str}
    """
    docs = read_documents(data_dir)
    chunk_id = 0
    chunks = []
    for doc in docs:
        for chunk_text_str in chunk_text(doc["text"], chunk_size, overlap):
            chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc["id"],
                "title": doc["title"],
                "text": chunk_text_str,
            })
            chunk_id += 1
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents("data", chunk_size=50, overlap=10)
    print(f"Total chunks: {len(chunks)}")
    if chunks:
        print(f"First chunk preview: {chunks[0]['text'][:100]}")
