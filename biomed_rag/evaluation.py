"""Retrieval and answer metrics.

Retrieval is scored at document level: the gold labels name papers, and two passages from
the same paper are one answer to the reader, not two.
"""

from __future__ import annotations

import math
from collections import OrderedDict

from pydantic import BaseModel, Field

from .records import Hit
from .text import tokenise


def ranked_pmids(hits: list[Hit]) -> list[str]:
    """Documents in rank order, keeping only the first passage from each."""
    return list(OrderedDict.fromkeys(h.pmid for h in hits))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1/rank of the first relevant document, 0 if none was retrieved."""
    for index, pmid in enumerate(ranked, start=1):
        if pmid in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG: rewards putting relevant documents near the top."""
    if not relevant:
        return 0.0
    gain = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranked[:k], start=1) if p in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return gain / ideal if ideal else 0.0


class RetrievalScore(BaseModel):
    retriever: str
    k: int
    questions: int
    recall: float
    precision: float
    mrr: float
    ndcg: float
    by_kind: dict[str, float] = Field(default_factory=dict)

    def row(self) -> str:
        return (
            f"{self.retriever:<10} recall@{self.k}={self.recall:.3f}  "
            f"P@{self.k}={self.precision:.3f}  MRR={self.mrr:.3f}  nDCG@{self.k}={self.ndcg:.3f}"
        )


def evaluate_retriever(
    retriever, questions: list, k: int = 5, max_per_document: int = 2
) -> RetrievalScore:  # noqa: ANN001
    """Average the metrics over a labelled question set, and break recall down by kind."""
    if not questions:
        raise ValueError("The evaluation set is empty.")

    recalls, precisions, rrs, ndcgs = [], [], [], []
    per_kind: dict[str, list[float]] = {}

    for question in questions:
        relevant = set(question.relevant)
        ranked = ranked_pmids(retriever.search(question.question, k, max_per_document))
        recall = recall_at_k(ranked, relevant, k)
        recalls.append(recall)
        precisions.append(precision_at_k(ranked, relevant, k))
        rrs.append(reciprocal_rank(ranked, relevant))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))
        per_kind.setdefault(question.kind, []).append(recall)

    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return RetrievalScore(
        retriever=getattr(retriever, "name", type(retriever).__name__),
        k=k,
        questions=len(questions),
        recall=round(mean(recalls), 4),
        precision=round(mean(precisions), 4),
        mrr=round(mean(rrs), 4),
        ndcg=round(mean(ndcgs), 4),
        by_kind={kind: round(mean(vals), 4) for kind, vals in sorted(per_kind.items())},
    )


# --------------------------------------------------------------- generation


class AnswerScore(BaseModel):
    """How well an answer is tied to the passages it was given."""

    sentences: int
    cited: int
    grounded: int
    citation_rate: float
    groundedness: float
    uncited_sentences: list[str] = Field(default_factory=list)
    ungrounded_sentences: list[str] = Field(default_factory=list)


def _supported(sentence: str, contexts: list[str], threshold: float) -> bool:
    wanted = set(tokenise(sentence))
    if not wanted:
        return True
    return any(len(wanted & set(tokenise(c))) / len(wanted) >= threshold for c in contexts)


def score_answer(answer, threshold: float = 0.6) -> AnswerScore:  # noqa: ANN001
    """Groundedness: the share of answer sentences supported by a retrieved passage.

    This is a lexical check, so it catches an answer that wandered away from its sources.
    It will not catch a sentence that reuses the source's words while reversing its meaning.
    """
    from .records import sentences as split

    contexts = [h.passage.text for h in answer.hits]
    body = [s for s in split(answer.text) if s]

    cited, grounded, uncited, ungrounded = 0, 0, [], []
    for sentence in body:
        if "[PMID" in sentence:
            cited += 1
        else:
            uncited.append(sentence)
        if _supported(sentence, contexts, threshold):
            grounded += 1
        else:
            ungrounded.append(sentence)

    total = max(len(body), 1)
    return AnswerScore(
        sentences=len(body),
        cited=cited,
        grounded=grounded,
        citation_rate=round(cited / total, 4),
        groundedness=round(grounded / total, 4),
        uncited_sentences=uncited,
        ungrounded_sentences=ungrounded,
    )
