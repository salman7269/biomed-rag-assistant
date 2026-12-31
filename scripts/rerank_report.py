"""Measure what the cross-encoder reranker adds on the labelled set, as a Markdown report.

    pip install -e ".[rerank]"
    python scripts/rerank_report.py > docs/benchmarks/reranker.md

The first run downloads the cross-encoder model (about 90 MB).
"""

from __future__ import annotations

import platform
import sys
from datetime import date

from biomed_rag.assistant import build_retrievers, with_reranker
from biomed_rag.chunking import chunk_corpus
from biomed_rag.config import Settings
from biomed_rag.corpus import sample_documents
from biomed_rag.evalset import eval_questions
from biomed_rag.evaluation import evaluate_retriever, ranked_pmids
from biomed_rag.retrieval.rerank import DEFAULT_CROSS_ENCODER
from biomed_rag.web.service import EXAMPLE_QUESTIONS

K = 5


def first_relevant_rank(retriever, question, k: int, cap: int) -> str:
    ranked = ranked_pmids(retriever.search(question.question, k, cap))
    for i, pmid in enumerate(ranked, start=1):
        if pmid in question.relevant:
            return str(i)
    return "not in top 5"


def main() -> None:
    settings = Settings(reranker="cross-encoder")
    documents = sample_documents()
    questions = eval_questions()
    passages = chunk_corpus(documents, settings.chunk_window, settings.chunk_stride)
    hybrid = build_retrievers(passages, settings)["hybrid"]
    reranked = with_reranker(hybrid, settings)
    model = settings.reranker_model or DEFAULT_CROSS_ENCODER

    rows = [
        ("hybrid", evaluate_retriever(hybrid, questions, K, settings.max_per_document)),
        ("hybrid + rerank", evaluate_retriever(reranked, questions, K, settings.max_per_document)),
    ]
    kinds = sorted(rows[0][1].by_kind)

    out = [
        "# Reranker benchmark",
        "",
        f"Cross-encoder `{model}` reranking the top {settings.rerank_candidates} hybrid "
        f"candidates, scored on the {len(questions)} labelled questions at k={K}.",
        f"Generated {date.today().isoformat()} by `scripts/rerank_report.py` "
        f"(Python {platform.python_version()}).",
        "",
        "| Retriever | Recall | Precision | MRR | nDCG | " + " | ".join(kinds) + " |",
        "|---|---|---|---|---|" + "---|" * len(kinds),
    ]
    for name, s in rows:
        out.append(
            f"| {name} | {s.recall:.3f} | {s.precision:.3f} | {s.mrr:.3f} | {s.ndcg:.3f} | "
            + " | ".join(f"{s.by_kind[k]:.3f}" for k in kinds)
            + " |"
        )

    lookup = {q.question: q for q in questions}
    out += [
        "",
        "## Rank of the first relevant paper on the demo's example questions",
        "",
        "| Question | Hybrid | Hybrid + rerank |",
        "|---|---|---|",
    ]
    for text in EXAMPLE_QUESTIONS:
        q = lookup[text]
        out.append(
            f"| {text} | {first_relevant_rank(hybrid, q, K, settings.max_per_document)} | "
            f"{first_relevant_rank(reranked, q, K, settings.max_per_document)} |"
        )
    out.append("")
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
