"""Caches, separated by what invalidates them.

Three things are worth caching here and they expire for different reasons, so they are
three caches rather than one:

* Embeddings never expire. The same text under the same model gives the same vector, so
  the key is the text and the model, and a hit is always correct.
* Answers expire. The same question over a changed index must produce a different answer,
  so the index version is part of the key. Caching on the question alone is the common
  bug: ingest new documents and the system keeps serving the old answer, confidently,
  with no sign anything is stale.

Everything is scoped by tenant. A cache shared across tenants would hand one tenant's
answer to another, which is the isolation failure the tenancy package exists to prevent.
"""

from .answers import AnswerCache
from .embedding import EmbeddingCache
from .store import CacheStats, DiskCache

__all__ = ["AnswerCache", "CacheStats", "DiskCache", "EmbeddingCache"]
