"""Second-stage reranking of the first stage's candidates.

The first stage (BM25, dense, or their fusion) scores the query and each passage
separately, so it can only match words or compare two independent embeddings. A
cross-encoder reads the question and one passage together and scores how well that
passage answers it, which is slower but catches what separate scoring misses, such as a
question about "thinking better" and a passage about "cognitive decline".

The cost is why it runs second: the first stage narrows the corpus to a few dozen
candidates, and only those are read by the reranker. Per-document capping is applied
after reranking, so the cap acts on the final order rather than on the first stage's.

Background: reranking the fused top candidates was the largest single gain reported in
"Conversational memory retrieval under a token budget" (arXiv 2612.40094, Dec 2026),
measured there on LongMemEval and LoCoMo. This module tests the same idea on this corpus;
the numbers in the README are this repository's own, not the paper's.
"""

from __future__ import annotations

from typing import Protocol

from ..records import Hit, Passage
from .diversity import diversify

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[Passage]) -> list[float]:
        """One relevance score per passage, higher is better."""
        ...


def reranker_input(passage: Passage) -> str:
    """What the reranker reads: the title for context, then the quotable text."""
    return f"{passage.title}. {passage.text}"


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder. Downloads its model on first use."""

    name = "cross-encoder"

    def __init__(self, model: str = "", max_length: int = 512) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError(
                'The cross-encoder reranker needs its extra: pip install ".[rerank]"'
            ) from exc
        self.model_name = model or DEFAULT_CROSS_ENCODER
        self._model = CrossEncoder(self.model_name, max_length=max_length)

    def score(self, query: str, passages: list[Passage]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, reranker_input(p)) for p in passages]
        return [float(s) for s in self._model.predict(pairs, show_progress_bar=False)]


class RerankingRetriever:
    """Wraps a first-stage retriever: take its top candidates, rerank, then cap and cut."""

    def __init__(self, base, reranker: Reranker, candidates: int = 20) -> None:  # noqa: ANN001
        if candidates < 1:
            raise ValueError("candidates must be at least 1.")
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        self.name = f"{getattr(base, 'name', 'base')}+rerank"

    @property
    def passages(self) -> list[Passage]:
        return self.base.passages

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        depth = max(self.candidates, k)
        # Uncapped, so the reranker sees every candidate the first stage ranked highly.
        first = self.base.search(query, depth, max_per_document=depth)
        if not first:
            return []
        scores = self.reranker.score(query, [h.passage for h in first])
        if len(scores) != len(first):
            raise RuntimeError("The reranker returned a different number of scores.")
        # Ties keep the first stage's order, so a flat reranker changes nothing.
        order = sorted(range(len(first)), key=lambda i: (-scores[i], i))
        reranked = [
            Hit(
                passage=first[i].passage,
                score=round(scores[i], 6),
                retriever=f"{first[i].retriever}+rerank",
            )
            for i in order
        ]
        return diversify(reranked, max(1, k), max_per_document)


def build_reranker(kind: str, model: str = "") -> Reranker | None:
    if kind == "none":
        return None
    if kind == "cross-encoder":
        return CrossEncoderReranker(model)
    raise ValueError(f"Unknown reranker: {kind}")
