#!/usr/bin/env python3
"""Entry point for the RAG pipeline."""

from src.pipeline import RagPipeline


def main():
    pipeline = RagPipeline("data")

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
