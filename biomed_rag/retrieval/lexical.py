"""BM25 ranking, implemented directly rather than pulled from a library.

BM25 is the baseline any retrieval system should have to beat, and it is short enough that
having it in the repository is clearer than a dependency.
"""

from __future__ import annotations

import math
from collections import Counter

from ..records import Hit, Passage
from ..text import DEFAULT_ANALYZER, Analyzer
from .diversity import diversify


class BM25Retriever:
    """Okapi BM25 over a passage collection.

    ``k1`` controls how quickly term frequency saturates; ``b`` how strongly scores are
    normalised by passage length. The defaults are the usual starting points.
    """

    name = "bm25"

    def __init__(
        self,
        passages: list[Passage],
        k1: float = 1.5,
        b: float = 0.75,
        analyzer: Analyzer = DEFAULT_ANALYZER,
        index_mesh: bool = True,
    ) -> None:
        self.passages = passages
        self.k1 = k1
        self.b = b
        self.analyzer = analyzer
        self.index_mesh = index_mesh
        # Title and MeSH terms are indexed with the body: they carry the topic, and a
        # question often uses the topic word ("immunotherapy") that the abstract never does.
        self._docs = [analyzer(p.indexed(index_mesh)) for p in passages]
        self._freqs = [Counter(d) for d in self._docs]
        self._lengths = [len(d) for d in self._docs]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

        document_freq: Counter[str] = Counter()
        for freq in self._freqs:
            document_freq.update(freq.keys())
        total = len(passages)
        # Lucene-style IDF: always positive, so a term in every passage adds nothing but
        # never subtracts.
        self._idf = {
            term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in document_freq.items()
        }

    def score(self, query: str) -> list[float]:
        terms = self.analyzer(query)
        scores = [0.0] * len(self.passages)
        if not terms or not self._avg_len:
            return scores
        for index, freq in enumerate(self._freqs):
            length = self._lengths[index]
            total = 0.0
            for term in terms:
                count = freq.get(term, 0)
                if not count:
                    continue
                denominator = count + self.k1 * (1 - self.b + self.b * length / self._avg_len)
                total += self._idf.get(term, 0.0) * count * (self.k1 + 1) / denominator
            scores[index] = total
        return scores

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        scored = sorted(
            ((s, i) for i, s in enumerate(self.score(query)) if s > 0),
            key=lambda pair: (-pair[0], pair[1]),
        )
        # Rank deeper than k, then cap per document, so one paper cannot take every slot.
        candidates = [
            Hit(passage=self.passages[i], score=round(s, 5), retriever=self.name)
            for s, i in scored[: max(1, k) * 4]
        ]
        return diversify(candidates, max(1, k), max_per_document)
