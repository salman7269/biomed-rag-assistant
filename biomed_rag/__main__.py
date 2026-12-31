"""Command line: ``python -m biomed_rag ask "..."``, ``benchmark``, ``ablate`` or ``serve``."""

from __future__ import annotations

import argparse
import sys

from .config import Settings, get_settings


def _settings(args: argparse.Namespace) -> Settings:
    settings = get_settings().model_copy()
    for field in ("retriever", "embeddings", "answerer", "reranker"):
        value = getattr(args, field, None)
        if value:
            setattr(settings, field, value)
    if getattr(args, "k", None):
        settings.top_k = args.k
    return settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biomed-rag", description="Biomedical RAG assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Answer a question from the indexed literature")
    ask.add_argument("question")
    ask.add_argument("--retriever", choices=["bm25", "dense", "hybrid"])
    ask.add_argument("--embeddings", choices=["lsa", "openai", "sentence-transformers"])
    ask.add_argument("--answerer", choices=["extractive", "openai", "anthropic", "azure"])
    ask.add_argument("--reranker", choices=["none", "cross-encoder"])
    ask.add_argument("-k", type=int, help="Passages to retrieve")
    ask.add_argument("--show-passages", action="store_true", help="Print what was retrieved")

    bench = sub.add_parser("benchmark", help="Score every retriever on the labelled set")
    bench.add_argument("-k", type=int, default=5)
    bench.add_argument("--embeddings", choices=["lsa", "openai", "sentence-transformers"])
    bench.add_argument("--reranker", choices=["none", "cross-encoder"])

    ablate = sub.add_parser("ablate", help="Measure what each index decision is worth")
    ablate.add_argument("-k", type=int, default=5)
    ablate.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")

    serve = sub.add_parser("serve", help="Start the local web demo (backend and UI)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print('The web demo needs its extra: pip install -e ".[web]"', file=sys.stderr)
            return 1
        print(f"Biomedical RAG demo on http://{args.host}:{args.port}")
        uvicorn.run("biomed_rag.web.app:app", host=args.host, port=args.port)
        return 0

    if args.command == "benchmark":
        from .benchmark import run_benchmark

        settings = get_settings().model_copy()
        if args.embeddings:
            settings.embeddings = args.embeddings
        if args.reranker:
            settings.reranker = args.reranker
        print(run_benchmark(settings, k=args.k).table())
        return 0

    if args.command == "ablate":
        from .benchmark import run_ablation

        print(run_ablation(args.retriever, k=args.k).table())
        return 0

    from .assistant import Assistant

    settings = _settings(args)
    result = Assistant(settings).ask(args.question)

    print(result.answer.text)
    print()
    if args.show_passages:
        print("Retrieved:")
        for hit in result.answer.hits:
            print(f"  [{hit.score:>8}] PMID {hit.pmid} ({hit.retriever}) {hit.passage.text[:70]}")
        print()
    print("Sources:")
    for pmid in result.answer.sources:
        print(f"  PMID {pmid} - https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
    print()
    print(
        f"Grounded {result.score.grounded}/{result.score.sentences} sentences, "
        f"{result.score.cited} cited."
    )
    if result.score.ungrounded_sentences:
        print("Not supported by any retrieved passage:")
        for sentence in result.score.ungrounded_sentences:
            print(f"  - {sentence}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
