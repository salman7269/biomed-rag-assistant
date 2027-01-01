"""Cache for embedding vectors.

The expensive part of ingestion, and the one that is safe to keep forever: the same text
under the same model is the same vector. The model identity is in the key, so switching
models cannot serve vectors from the old one.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .store import DiskCache


class EmbeddingCache:
    """Wraps an embedder, serving known vectors from disk and computing the rest."""

    def __init__(self, embedder, root: str, tenant: str = "shared") -> None:  # noqa: ANN001
        self.embedder = embedder
        self.cache = DiskCache(root=root, namespace=f"embeddings/{tenant}")

    @property
    def name(self) -> str:
        return getattr(self.embedder, "name", "unknown")

    def _key(self, text: str) -> str:
        # The model name and vector width are in the key, so a change of either is a
        # miss rather than a silently mismatched vector.
        width = getattr(self.embedder, "dimensions", 0)
        material = f"{self.name}:{width}:{text}".encode()
        return hashlib.sha256(material).hexdigest()

    def encode(self, texts: list[str]) -> np.ndarray:
        """Vectors for these texts, computing only the ones not already stored."""
        if not texts:
            return np.zeros((0, 1))

        keys = [self._key(t) for t in texts]
        found: dict[int, list[float]] = {}
        missing: list[int] = []
        for i, key in enumerate(keys):
            cached = self.cache.get(key)
            if cached is None:
                missing.append(i)
            else:
                found[i] = cached

        if missing:
            computed = np.asarray(
                self.embedder.encode([texts[i] for i in missing]), dtype=np.float64
            )
            for slot, i in enumerate(missing):
                vector = computed[slot].tolist()
                found[i] = vector
                self.cache.set(keys[i], vector)

        return np.asarray([found[i] for i in range(len(texts))], dtype=np.float64)

    # The store and the retrievers call through to the wrapped embedder for everything
    # else, so a cached embedder is a drop-in replacement for a plain one.
    def fit(self, texts: list[str]):  # noqa: ANN201
        return self.embedder.fit(texts)

    @property
    def is_fitted(self) -> bool:
        return bool(getattr(self.embedder, "is_fitted", False))

    @property
    def dimensions(self) -> int:
        return int(getattr(self.embedder, "dimensions", 0))

    def state_dict(self) -> dict:
        return self.embedder.state_dict()

    def load_state(self, state: dict):  # noqa: ANN201
        # The vectors on disk belong to the fitted state being restored. If the encoder
        # refuses the state, the cached vectors are not comparable to anything this
        # encoder will produce, so they go.
        try:
            return self.embedder.load_state(state)
        except ValueError:
            self.cache.clear()
            raise
