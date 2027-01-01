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


def _tenant(args: argparse.Namespace) -> int:
    """Add or list tenants. A new key is printed once and never stored in the clear."""
    import json
    import secrets
    from pathlib import Path

    from .tenancy import Tenant, TenantRegistry
    from .tenancy.registry import key_digest

    path = Path(args.registry or get_settings().tenant_registry)

    if args.action == "list":
        if not path.exists():
            print(f"No registry at {path}.", file=sys.stderr)
            return 1
        for t in TenantRegistry.from_file(path).tenants:
            print(f"  {t.tenant_id:24} {t.name}")
        return 0

    if not args.id or not args.name:
        print("tenant add needs --id and --name", file=sys.stderr)
        return 1

    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"tenants": []}
    if any(e.get("tenant_id") == args.id for e in raw["tenants"]):
        print(f"Tenant {args.id!r} already exists.", file=sys.stderr)
        return 1

    tenant = Tenant(tenant_id=args.id, name=args.name)
    api_key = f"brag_{secrets.token_urlsafe(32)}"
    raw["tenants"].append(
        {"tenant_id": tenant.tenant_id, "name": tenant.name, "keys": [key_digest(api_key)]}
    )
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    print(f"Added {tenant.name} ({tenant.tenant_id}); collection {tenant.collection}")
    print(f"\n  API key: {api_key}\n")
    print("Only the digest is stored. This key cannot be recovered; issue a new one if lost.")
    return 0


def _warn_if_measuring_a_real_corpus() -> None:
    """Say so when CORPUS is set but the measurement ignores it.

    benchmark and ablate score against the 26 labelled questions, and those labels name
    papers in the bundled corpus. Pointing them at an ingested store would score real
    papers against an answer key written for different ones and report a recall near
    zero, which reads as a broken retriever rather than a missing answer key. They stay
    on the bundled corpus, and say so rather than ignoring the setting quietly.
    """
    if get_settings().corpus != "sample":
        print(
            "Note: measuring on the bundled labelled corpus, not the ingested store. "
            "The labelled questions name papers in the bundled corpus.",
            file=sys.stderr,
        )


def _ingest(args: argparse.Namespace) -> int:
    """Fetch, chunk and index real records. Safe to re-run: stored passages are skipped."""
    from .assistant import open_store
    from .chunking import chunk_document
    from .ingest import PubMedClient, PubMedError

    settings = _settings(args)
    if args.path:
        settings.chroma_path = args.path

    client = PubMedClient(api_key=settings.pubmed_api_key)
    documents: dict[str, object] = {}
    try:
        for query in args.query:
            found = client.collect(query, limit=args.limit)
            print(f"  {len(found):>5} records with abstracts  {query}")
            for document in found:
                documents.setdefault(document.pmid, document)
    except PubMedError as exc:
        print(f"PubMed: {exc}", file=sys.stderr)
        return 1

    if not documents:
        print("No records with abstracts matched those queries.", file=sys.stderr)
        return 1

    passages = [p for d in documents.values() for p in chunk_document(d)]
    store = open_store(settings)
    if args.reset:
        store.reset()
    added = store.add(passages)

    print(
        f"\n{len(documents)} documents, {len(passages)} passages, "
        f"{added} newly indexed. Store now holds {len(store)} passages at {settings.chroma_path}."
    )
    print("Point the assistant at it with CORPUS=chroma in .env, then: biomed-rag serve")
    return 0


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

    ingest = sub.add_parser("ingest", help="Fetch real records from PubMed into the vector store")
    ingest.add_argument("--query", required=True, action="append", help="PubMed query (repeatable)")
    ingest.add_argument("--limit", type=int, default=200, help="Records per query (default 200)")
    ingest.add_argument("--embeddings", choices=["lsa", "openai", "sentence-transformers"])
    ingest.add_argument("--path", help="Where the store lives (default CHROMA_PATH, or .chroma)")
    ingest.add_argument("--reset", action="store_true", help="Empty the store before indexing")

    tenant = sub.add_parser("tenant", help="Manage tenants for a multi-tenant deployment")
    tenant.add_argument("action", choices=["add", "list"])
    tenant.add_argument("--id", help="Tenant id: lowercase letters, digits and hyphens")
    tenant.add_argument("--name", help="Display name")
    tenant.add_argument("--registry", help="Registry file (default TENANT_REGISTRY)")

    sub.add_parser("serve-mcp", help="Expose the index over MCP on stdin and stdout")

    serve = sub.add_parser("serve", help="Start the local web demo (backend and UI)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "tenant":
        return _tenant(args)

    if args.command == "serve-mcp":
        from .mcp import serve_stdio
        from .mcp.tools import build_server

        serve_stdio(build_server(get_settings()))
        return 0

    if args.command == "ingest":
        return _ingest(args)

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

        _warn_if_measuring_a_real_corpus()
        settings = get_settings().model_copy()
        if args.embeddings:
            settings.embeddings = args.embeddings
        if args.reranker:
            settings.reranker = args.reranker
        print(run_benchmark(settings, k=args.k).table())
        return 0

    if args.command == "ablate":
        from .benchmark import run_ablation

        _warn_if_measuring_a_real_corpus()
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
