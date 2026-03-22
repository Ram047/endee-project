#!/usr/bin/env python3
"""
Command-line interface for the Endee RAG system.

Usage:
  python -m src.cli ingest --path docs/
  python -m src.cli ask "What is the company's refund policy?"
  python -m src.cli ask "Summarize the product roadmap" --top-k 8
  python -m src.cli reset
"""

import argparse
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

from src.rag_engine import RAGEngine, Document


def cmd_ingest(args: argparse.Namespace) -> None:
    engine = RAGEngine()
    path = args.path
    total = 0

    if os.path.isfile(path):
        total = engine.ingest_text_file(path, title=args.title)
    elif os.path.isdir(path):
        for fname in sorted(os.listdir(path)):
            if not fname.endswith(".txt"):
                continue
            fpath = os.path.join(path, fname)
            n = engine.ingest_text_file(fpath)
            print(f"  ✓ {fname} → {n} vectors")
            total += n
    else:
        print(f"Error: '{path}' is not a file or directory.", file=sys.stderr)
        sys.exit(1)

    print(f"\nIngestion complete. Total vectors upserted: {total}")


def cmd_ask(args: argparse.Namespace) -> None:
    engine = RAGEngine()
    response = engine.ask(args.question, top_k=args.top_k)

    print("\n" + "═" * 72)
    print(f"  QUESTION: {response.question}")
    print("═" * 72)
    print(f"\n{response.answer}\n")

    if response.sources:
        print("─" * 72)
        print("SOURCES:")
        for i, src in enumerate(response.sources, 1):
            print(f"  [{i}] {src['title']}  (similarity: {src['score']})")
            if src["source"]:
                print(f"       {src['source']}")
    print("═" * 72 + "\n")

    if args.json:
        payload = {
            "question": response.question,
            "answer": response.answer,
            "sources": response.sources,
            "chunks": [
                {
                    "id": c.chunk_id,
                    "title": c.title,
                    "score": c.score,
                    "text_preview": c.text[:150],
                }
                for c in response.retrieved_chunks
            ],
        }
        print(json.dumps(payload, indent=2))


def cmd_reset(args: argparse.Namespace) -> None:
    confirm = input("This will delete the entire index. Type 'yes' to confirm: ")
    if confirm.strip().lower() != "yes":
        print("Aborted.")
        return
    engine = RAGEngine()
    engine.delete_index()
    print("Index deleted.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rag-endee",
        description="RAG system powered by Endee vector database",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest documents into Endee")
    p_ingest.add_argument("--path", required=True, help="File or directory of .txt files")
    p_ingest.add_argument("--title", default=None, help="Optional title override (single file only)")
    p_ingest.set_defaults(func=cmd_ingest)

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question using the RAG pipeline")
    p_ask.add_argument("question", help="Your question")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve (default: 5)")
    p_ask.add_argument("--json", action="store_true", help="Also print JSON output")
    p_ask.set_defaults(func=cmd_ask)

    # reset
    p_reset = sub.add_parser("reset", help="Delete the Endee index")
    p_reset.set_defaults(func=cmd_reset)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
