"""A persistent Chroma-backed passage index.

Why this exists: the in-memory dense index is rebuilt on every process start and holds
every vector in RAM. That is fine for a few hundred passages and wrong for a corpus of
real records, where embedding the collection is the expensive step and should happen once.

What it does not change: embeddings are computed by this project's own ``Embedder``, not by
Chroma. Chroma is used purely as storage and nearest-neighbour search over vectors handed
to it. That keeps one encoder in front of both the stored passages and the query, which is
the only way the two are comparable, and it keeps the ablation honest, because the same
embedder can be swapped underneath either store.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..embeddings import Embedder
from ..records import Hit, Passage
from ..retrieval.diversity import diversify

#: Chroma rejects a metadata value that is not a scalar, so lists are stored as JSON.
_LIST_FIELDS = ("mesh",)


def _is_array(value: Any) -> bool:
    return isinstance(value, np.ndarray)


class ChromaStoreError(RuntimeError):
    """Raised when the store cannot be opened, written or queried."""


def _require_chromadb():  # noqa: ANN202 - the SDK type is only present when installed
    try:
        import chromadb
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ChromaStoreError(
            "The chromadb package is required for a persistent store. "
            'Install it with: pip install ".[chroma]"'
        ) from exc
    return chromadb


def _to_metadata(passage: Passage) -> dict[str, Any]:
    record = passage.model_dump()
    text = record.pop("text")
    for field in _LIST_FIELDS:
        record[field] = json.dumps(record.get(field) or [])
    record["_text"] = text
    return record


def _from_metadata(metadata: dict[str, Any], document: str) -> Passage:
    record = dict(metadata)
    record.pop("_text", None)
    for field in _LIST_FIELDS:
        raw = record.get(field)
        record[field] = json.loads(raw) if isinstance(raw, str) else (raw or [])
    record["text"] = document
    return Passage(**record)


class ChromaStore:
    """Passages and their vectors, persisted to disk.

    ``path`` is a directory Chroma owns. Opening the same path again reopens the same
    collection, so an indexed corpus survives a restart.
    """

    name = "chroma"

    def __init__(
        self,
        path: str | Path,
        embedder: Embedder,
        collection: str = "passages",
        index_mesh: bool = True,
    ) -> None:
        chromadb = _require_chromadb()
        self.path = Path(path)
        self.embedder = embedder
        self.index_mesh = index_mesh
        self.path.mkdir(parents=True, exist_ok=True)
        self._state_file = self.path / "embedder-state.npz"
        try:
            self._client = chromadb.PersistentClient(path=str(self.path))
            # Cosine, to match the unit-normalised vectors every Embedder returns.
            self._collection = self._client.get_or_create_collection(
                name=collection, metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:  # pragma: no cover - surfaces as a readable error
            raise ChromaStoreError(
                f"Could not open the Chroma store at {self.path}: {exc}"
            ) from exc
        self._restore_embedder()

    # -- encoder state ------------------------------------------------------
    #
    # The encoder that answers a query must be the one that wrote the stored vectors.
    # For a corpus-fitted backend such as LSA that means persisting its fitted state
    # beside the collection: reopening with a fresh, unfitted encoder would compare
    # query vectors against a basis they were never built in, and every score would be
    # quietly wrong. Hosted encoders are stateless, so this is a no-op for them.

    def _supports_state(self) -> bool:
        return callable(getattr(self.embedder, "state_dict", None)) and callable(
            getattr(self.embedder, "load_state", None)
        )

    def _save_embedder(self) -> None:
        if not self._supports_state():
            return
        state = self.embedder.state_dict()
        np.savez(
            self._state_file,
            meta=np.array(json.dumps({k: v for k, v in state.items() if not _is_array(v)})),
            **{k: np.asarray(v) for k, v in state.items() if _is_array(v)},
        )

    def _restore_embedder(self) -> None:
        if not self._supports_state() or not self._state_file.exists():
            return
        with np.load(self._state_file, allow_pickle=False) as data:
            state: dict[str, Any] = json.loads(str(data["meta"]))
            for key in data.files:
                if key != "meta":
                    state[key] = data[key]
        self.embedder.load_state(state)

    # -- writing ------------------------------------------------------------

    def __len__(self) -> int:
        return int(self._collection.count())

    @property
    def is_empty(self) -> bool:
        return len(self) == 0

    def add(self, passages: list[Passage], batch_size: int = 256) -> int:
        """Embed and store passages, in batches, skipping ones already stored.

        Batching matters on a hosted encoder: one request per passage is slow and hits
        rate limits, and one request for the whole corpus exceeds the payload limit.
        """
        if not passages:
            return 0
        fresh = self._without_existing(passages)
        if not fresh:
            return 0

        # The encoder is fitted on the text actually being indexed. A corpus-fitted
        # backend such as LSA needs this; a hosted model ignores it.
        texts = [p.indexed(self.index_mesh) for p in fresh]
        if not getattr(self.embedder, "is_fitted", False):
            self.embedder.fit(texts)
            self._save_embedder()

        for start in range(0, len(fresh), batch_size):
            chunk = fresh[start : start + batch_size]
            chunk_texts = [p.indexed(self.index_mesh) for p in chunk]
            vectors = np.asarray(self.embedder.encode(chunk_texts), dtype=np.float64)
            if vectors.shape[0] != len(chunk):
                raise ChromaStoreError(
                    f"The embedder returned {vectors.shape[0]} vectors for {len(chunk)} passages."
                )
            self._collection.add(
                ids=[p.passage_id for p in chunk],
                embeddings=vectors.tolist(),
                documents=[p.text for p in chunk],
                metadatas=[_to_metadata(p) for p in chunk],
            )
        return len(fresh)

    def _without_existing(self, passages: list[Passage]) -> list[Passage]:
        """Drop passages already in the collection, so re-ingesting is safe to repeat."""
        unique: dict[str, Passage] = {}
        for passage in passages:
            unique.setdefault(passage.passage_id, passage)
        ids = list(unique)
        found: set[str] = set()
        for start in range(0, len(ids), 512):
            batch = ids[start : start + 512]
            existing = self._collection.get(ids=batch, include=[])
            found.update(existing.get("ids") or [])
        return [p for pid, p in unique.items() if pid not in found]

    def reset(self) -> None:
        """Drop every stored passage, keeping the collection itself."""
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    # -- reading ------------------------------------------------------------

    @property
    def passages(self) -> list[Passage]:
        """Every stored passage. Used by the lexical index and the evaluation harness."""
        stored = self._collection.get(include=["documents", "metadatas"])
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        return [_from_metadata(m, d) for m, d in zip(metadatas, documents, strict=False)]

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        """Nearest neighbours for one query, then the same per-document cap as elsewhere."""
        if not query.strip() or self.is_empty:
            return []
        vector = np.asarray(self.embedder.encode([query]), dtype=np.float64)
        if vector.size == 0:
            return []
        # Over-fetch so the per-document cap still has candidates to choose between.
        depth = max(k * max(max_per_document, 1) * 4, k)
        result = self._collection.query(
            query_embeddings=vector[0].tolist(),
            n_results=min(depth, max(len(self), 1)),
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits = [
            Hit(
                passage=_from_metadata(metadata, document),
                # Chroma returns cosine distance; report similarity, as the other
                # retrievers do, so fused rankings and thresholds stay comparable.
                score=round(1.0 - float(distance), 6),
                retriever=self.name,
            )
            for document, metadata, distance in zip(documents, metadatas, distances, strict=False)
        ]
        return diversify(hits, k=k, max_per_document=max_per_document)
