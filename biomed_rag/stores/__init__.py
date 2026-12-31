"""Persistent vector stores.

The in-memory matrix in ``retrieval/dense.py`` is the right index for a few hundred
passages: an exact scan beats an approximate index at that size and has perfect recall.
It stops being right once the collection outgrows memory, or once rebuilding the index on
every process start costs more than keeping it.

This package holds the persistent alternative, behind the same retriever interface, so
hybrid search, the reranker and the evaluation harness do not know which one they are on.
"""

from .chroma import ChromaStore, ChromaStoreError

__all__ = ["ChromaStore", "ChromaStoreError"]
