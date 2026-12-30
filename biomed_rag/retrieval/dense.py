"""Dense vector retrieval over passage embeddings."""

from __future__ import annotations

import numpy as np

from ..embeddings import Embedder
from ..records import Hit, Passage
from .diversity import diversify


class DenseRetriever:
    """Cosine similarity against an embedding matrix.

    The index is a plain matrix. At this corpus size an exact scan is faster than any
    approximate index would be; swap in FAISS or a vector database when the collection is
    large enough for the recall trade-off to be worth it.
    """

    name = "dense"

    def __init__(
        self, passages: list[Passage], embedder: Embedder, index_mesh: bool = True
    ) -> None:
        self.passages = passages
        self.embedder = embedder
        self.index_mesh = index_mesh
        texts = [p.indexed(index_mesh) for p in passages]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts) if texts else np.zeros((0, 1))

    def score(self, query: str) -> list[float]:
        if not len(self.matrix):
            return [0.0] * len(self.passages)
        vector = self.embedder.encode([query])
        # Both sides are unit length, so the dot product is the cosine.
        return list((self.matrix @ vector.T).ravel())

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        scored = sorted(
            ((s, i) for i, s in enumerate(self.score(query)) if s > 0),
            key=lambda pair: (-pair[0], pair[1]),
        )
        # Rank deeper than k, then cap per document, so one paper cannot take every slot.
        candidates = [
            Hit(passage=self.passages[i], score=round(float(s), 5), retriever=self.name)
            for s, i in scored[: max(1, k) * 4]
        ]
        return diversify(candidates, max(1, k), max_per_document)
