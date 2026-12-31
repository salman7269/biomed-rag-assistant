"""Compare the retrievers over the labelled set, so a change can be judged by its effect."""

from __future__ import annotations

from pydantic import BaseModel

from .assistant import build_retrievers, with_reranker
from .chunking import chunk_corpus
from .config import Settings
from .corpus import sample_documents
from .evalset import EvalQuestion, eval_questions
from .evaluation import RetrievalScore, evaluate_retriever, ranked_pmids
from .records import Document


class Benchmark(BaseModel):
    k: int
    scores: list[RetrievalScore]
    hardest: list[str] = []

    def table(self) -> str:
        if not self.scores:
            return "No retrievers were evaluated."
        kinds = sorted({k for s in self.scores for k in s.by_kind})
        header = f"{'retriever':<14}{'recall':>8}{'prec':>8}{'MRR':>8}{'nDCG':>8}" + "".join(
            f"{k[:9]:>11}" for k in kinds
        )
        lines = [
            f"Retrieval over {self.scores[0].questions} labelled questions, k={self.k}",
            "",
            header,
            "-" * len(header),
        ]
        for score in self.scores:
            row = (
                f"{score.retriever:<14}{score.recall:>8.3f}{score.precision:>8.3f}"
                f"{score.mrr:>8.3f}{score.ndcg:>8.3f}"
            )
            row += "".join(f"{score.by_kind.get(k, 0.0):>11.3f}" for k in kinds)
            lines.append(row)
        if self.hardest:
            lines += ["", f"Questions no retriever answered at k={self.k}:"]
            lines += [f"  - {q}" for q in self.hardest]
        return "\n".join(lines)


def run_benchmark(
    settings: Settings | None = None,
    documents: list[Document] | None = None,
    questions: list[EvalQuestion] | None = None,
    k: int = 5,
    reranker=None,  # noqa: ANN001 - any object with score(query, passages)
) -> Benchmark:
    """Score each first-stage retriever, plus the hybrid with reranking when one is set."""
    settings = settings or Settings()
    documents = documents if documents is not None else sample_documents()
    questions = questions if questions is not None else eval_questions()

    passages = chunk_corpus(documents, settings.chunk_window, settings.chunk_stride)
    retrievers = build_retrievers(passages, settings)
    scores = [
        evaluate_retriever(retrievers[name], questions, k, settings.max_per_document)
        for name in ("bm25", "dense", "hybrid")
    ]
    reranked = with_reranker(retrievers["hybrid"], settings, reranker)
    if reranked is not retrievers["hybrid"]:
        retrievers["hybrid+rerank"] = reranked
        scores.append(evaluate_retriever(reranked, questions, k, settings.max_per_document))

    # A question every retriever misses is a corpus or chunking problem, not a ranking one.
    hardest = []
    for question in questions:
        relevant = set(question.relevant)
        if not any(
            relevant & set(ranked_pmids(r.search(question.question, k, settings.max_per_document)))
            for r in retrievers.values()
        ):
            hardest.append(question.question)

    return Benchmark(k=k, scores=scores, hardest=hardest)


class AblationRow(BaseModel):
    variant: str
    note: str
    recall: float
    ndcg: float
    mrr: float
    multi_recall: float


class Ablation(BaseModel):
    k: int
    retriever: str
    rows: list[AblationRow]

    def table(self) -> str:
        header = f"{'variant':<22}{'recall':>9}{'nDCG':>9}{'MRR':>9}{'multi':>9}   note"
        lines = [
            f"Ablation on the {self.retriever} retriever, k={self.k}",
            "",
            header,
            "-" * (len(header) + 20),
        ]
        baseline = self.rows[0] if self.rows else None
        for row in self.rows:
            delta = ""
            if baseline and row is not baseline:
                delta = f"  ({row.recall - baseline.recall:+.3f} recall)"
            lines.append(
                f"{row.variant:<22}{row.recall:>9.3f}{row.ndcg:>9.3f}"
                f"{row.mrr:>9.3f}{row.multi_recall:>9.3f}   {row.note}{delta}"
            )
        return "\n".join(lines)


#: Each variant turns off one decision, so the row shows what that decision bought.
ABLATIONS: list[tuple[str, str, dict]] = [
    ("full", "every index feature on", {}),
    ("no MeSH terms", "index title and body only", {"index_mesh": False}),
    ("no stemming", "exact token match only", {"use_stemming": False}),
    ("no diversification", "one paper may take every slot", {"max_per_document": 99}),
    (
        "none of the three",
        "plain BM25 over raw text",
        {"index_mesh": False, "use_stemming": False, "max_per_document": 99},
    ),
]


def run_ablation(
    retriever: str = "hybrid",
    settings: Settings | None = None,
    documents: list[Document] | None = None,
    questions: list[EvalQuestion] | None = None,
    k: int = 5,
) -> Ablation:
    """Re-measure the same question set with one index decision removed at a time."""
    base = settings or Settings()
    documents = documents if documents is not None else sample_documents()
    questions = questions if questions is not None else eval_questions()

    rows: list[AblationRow] = []
    for variant, note, overrides in ABLATIONS:
        current = base.model_copy(update=overrides)
        passages = chunk_corpus(documents, current.chunk_window, current.chunk_stride)
        built = build_retrievers(passages, current)
        score = evaluate_retriever(built[retriever], questions, k, current.max_per_document)
        rows.append(
            AblationRow(
                variant=variant,
                note=note,
                recall=score.recall,
                ndcg=score.ndcg,
                mrr=score.mrr,
                multi_recall=score.by_kind.get("multi", 0.0),
            )
        )
    return Ablation(k=k, retriever=retriever, rows=rows)
