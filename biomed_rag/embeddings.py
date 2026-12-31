"""Embedding backends.

The default backend is latent semantic analysis: TF-IDF followed by a truncated SVD, fitted
on the corpus itself. It needs no download and no key, and unlike a keyword index it does
generalise, because terms that co-occur across the corpus end up close together. It is a
weaker representation than a trained sentence encoder, so treat the offline numbers as a
floor rather than as the system's ceiling. Configure a real backend to see the real figure.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Protocol

import numpy as np

from .text import DEFAULT_ANALYZER, Analyzer


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> Embedder: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class LsaEmbedder:
    """TF-IDF with a truncated SVD, fitted on the corpus. No network, no keys."""

    name = "lsa"

    def __init__(self, dimensions: int = 128, analyzer: Analyzer = DEFAULT_ANALYZER) -> None:
        self.dimensions = dimensions
        self.analyzer = analyzer
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)
        self.components: np.ndarray = np.zeros((0, 0))

    # -- fitting ------------------------------------------------------------

    def _tfidf(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float64)
        for i, text in enumerate(texts):
            counts = Counter(self.analyzer(text))
            if not counts:
                continue
            longest = max(counts.values())
            for term, count in counts.items():
                column = self.vocabulary.get(term)
                if column is None:
                    continue
                # Sublinear term frequency: a term repeated ten times is not ten times
                # more about the topic than a term seen once.
                rows[i, column] = (1 + math.log(count)) / (1 + math.log(longest))
        return rows * self.idf

    def fit(self, texts: list[str]) -> LsaEmbedder:
        tokenised = [self.analyzer(t) for t in texts]
        vocabulary = sorted({term for doc in tokenised for term in doc})
        self.vocabulary = {term: i for i, term in enumerate(vocabulary)}

        document_freq = np.zeros(len(vocabulary))
        for doc in tokenised:
            for term in set(doc):
                document_freq[self.vocabulary[term]] += 1
        total = max(len(texts), 1)
        self.idf = np.log((1 + total) / (1 + document_freq)) + 1.0

        matrix = self._tfidf(texts)
        rank = min(self.dimensions, *matrix.shape) if min(matrix.shape) else 0
        if rank < 1:
            self.components = np.zeros((len(vocabulary), 0))
            return self
        # Right singular vectors are the latent topic basis; queries fold in against them.
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self.components = vt[:rank].T
        return self

    # -- encoding -----------------------------------------------------------

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.vocabulary or self.components.shape[1] == 0:
            return np.zeros((len(texts), 1))
        return _unit(self._tfidf(texts) @ self.components)

    # -- persistence --------------------------------------------------------
    #
    # A corpus-fitted encoder has to be stored alongside the vectors it produced.
    # Refitting on reopen is not equivalent: fit on a different passage set and the
    # latent basis moves, so stored vectors and query vectors stop being comparable
    # and every similarity silently becomes meaningless. A hosted encoder is
    # stateless and needs none of this.

    @property
    def is_fitted(self) -> bool:
        return bool(self.vocabulary) and self.components.size > 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimensions": self.dimensions,
            "vocabulary": self.vocabulary,
            "idf": self.idf,
            "components": self.components,
        }

    def load_state(self, state: dict[str, Any]) -> LsaEmbedder:
        if state.get("name") != self.name:
            raise ValueError(
                f"Stored state was written by {state.get('name')!r}, not {self.name!r}. "
                "Re-index the collection with the embedder you intend to query it with."
            )
        self.dimensions = int(state["dimensions"])
        self.vocabulary = dict(state["vocabulary"])
        self.idf = np.asarray(state["idf"], dtype=np.float64)
        self.components = np.asarray(state["components"], dtype=np.float64)
        return self


class OpenAIEmbedder:
    """Embeddings from the OpenAI API. Requires a key and network access."""

    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", api_key: str = "") -> None:
        self.model = model
        self.api_key = api_key
        self._client = None

    def _get_client(self):  # noqa: ANN202 - the SDK type is only available when installed
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    "The openai package is required for EMBEDDINGS=openai. "
                    'Install it with: pip install ".[openai]"'
                ) from exc
            self._client = OpenAI(api_key=self.api_key or None)
        return self._client

    def fit(self, texts: list[str]) -> OpenAIEmbedder:
        return self  # a hosted model needs no fitting

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1))
        response = self._get_client().embeddings.create(model=self.model, input=texts)
        return _unit(np.array([item.embedding for item in response.data], dtype=np.float64))


class SentenceTransformerEmbedder:
    """A local sentence-transformers model, for running without an API."""

    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model
        self._model = None

    def _get_model(self):  # noqa: ANN202 - optional dependency
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    "The sentence-transformers package is required for "
                    'EMBEDDINGS=sentence-transformers. Install it with: pip install ".[local]"'
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1))
        return _unit(np.asarray(self._get_model().encode(texts), dtype=np.float64))


def build_embedder(
    backend: str,
    *,
    dimensions: int = 128,
    api_key: str = "",
    model: str = "",
    analyzer: Analyzer = DEFAULT_ANALYZER,
) -> Embedder:
    if backend == "lsa":
        return LsaEmbedder(dimensions=dimensions, analyzer=analyzer)
    if backend == "openai":
        return OpenAIEmbedder(model=model or "text-embedding-3-small", api_key=api_key)
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model=model or "sentence-transformers/all-MiniLM-L6-v2")
    raise ValueError(f"Unknown embedding backend: {backend}")
