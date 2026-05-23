#!/usr/bin/env python3
"""Entry point for the RAG pipeline."""

from src.pipeline import RagPipeline


def main():
    import os
    index_path = ".rag_index"
    if os.path.exists(f"{index_path}.vectorizer"):
        print("Loading saved index...")
        pipeline = RagPipeline.load_index(index_path)
    else:
        print("Building index from scratch...")
        pipeline = RagPipeline("data")
        pipeline.save_index(index_path)
        print("Index saved.\n")

    print("RAG Pipeline — Enter a query to search your documents.")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        results = pipeline.retrieve(query, k=3)
        print(f"\nTop {len(results)} results:")
        for score, meta in results:
            print(f"\n--- [{meta['title']}] (score: {score:.3f}) ---")
            print(meta['text'][:200])
        print()


if __name__ == "__main__":
    main()
