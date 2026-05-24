#!/usr/bin/env python3
"""Entry point for the RAG pipeline."""

import argparse
import os

from src.pipeline import RagPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG search pipeline")
    parser.add_argument(
        "--method", "-m",
        choices=["tfidf", "bm25"],
        default="tfidf",
        help="Retrieval method (default: tfidf)",
    )
    parser.add_argument(
        "--k1",
        type=float,
        default=1.5,
        help="BM25 term-frequency saturation parameter (default: 1.5)",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.75,
        help="BM25 length normalization parameter (default: 0.75)",
    )
    args = parser.parse_args()

    index_path = ".rag_index"
    method = args.method

    vec_path = f"{index_path}.{method}.vectorizer"
    store_path = f"{index_path}.{method}.store"
    index_file = f"{index_path}.{method}.index"

    if method == "tfidf":
        exists = os.path.exists(vec_path) and os.path.exists(store_path)
    else:
        exists = os.path.exists(vec_path) and os.path.exists(index_file)

    if exists:
        print(f"Loading saved {method} index...")
        pipeline = RagPipeline.load_index(index_path, method=method)
    else:
        print(f"Building {method} index from scratch...")
        pipeline = RagPipeline("data", method=method)
        pipeline.save_index(index_path)
        print("Index saved.\n")

    print(f"RAG Pipeline ({method}) — Enter a query to search your documents.")
    if method == "bm25":
        print(f"BM25 parameters: k1={args.k1}, b={args.b}")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        results = pipeline.retrieve(query, k=3, k1=args.k1, b=args.b)
        print(f"\nTop {len(results)} results:")
        for score, meta in results:
            print(f"\n--- [{meta['title']}] (score: {score:.3f}) ---")
            print(meta['text'][:200])
        print()


if __name__ == "__main__":
    main()
