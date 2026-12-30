"""Hybrid retrieval by reciprocal rank fusion.

BM25 and a dense index fail in different ways. BM25 misses a passage that never uses the
query's words; the dense index drifts to passages that are merely on the same topic and
is weak on exact identifiers such as "HLA-B*57:01" or "CYP2C9". Fusing their rankings
keeps a passage that either retriever was confident about.

Reciprocal rank fusion combines ranks rather than scores, so it needs no score
normalisation between two retrievers whose scales have nothing to do with each other.
"""

from __future__ import annotations

from ..records import Hit, Passage
from .diversity import diversify


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list, k_rrf: int = 60, depth: int = 20) -> None:
        if not retrievers:
            raise ValueError("Hybrid retrieval needs at least one retriever.")
        self.retrievers = retrievers
        # k_rrf damps the weight of top ranks; 60 is the value from the original paper.
        self.k_rrf = k_rrf
        self.depth = depth

    @property
    def passages(self) -> list[Passage]:
        return self.retrievers[0].passages

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        fused: dict[str, float] = {}
        seen: dict[str, Passage] = {}
        contributors: dict[str, list[str]] = {}

        for retriever in self.retrievers:
            # Fuse uncapped lists: diversifying twice would discard candidates the
            # other retriever still needed to vote on.
            ranked = retriever.search(query, self.depth, max_per_document=self.depth)
            for rank, hit in enumerate(ranked, start=1):
                key = hit.passage.passage_id
                fused[key] = fused.get(key, 0.0) + 1.0 / (self.k_rrf + rank)
                seen[key] = hit.passage
                contributors.setdefault(key, []).append(retriever.name)

        order = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
        candidates = [
            Hit(
                passage=seen[key],
                score=round(score, 6),
                retriever="+".join(contributors[key]),
            )
            for key, score in order
        ]
        return diversify(candidates, max(1, k), max_per_document)
