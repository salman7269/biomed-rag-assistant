"""A small disk-backed key/value cache with an in-process layer in front of it."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def as_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
        }


@dataclass
class DiskCache:
    """Namespaced JSON entries under a directory, with an optional time to live.

    Writes go through a temporary file and an atomic replace, so a process killed
    mid-write leaves the previous entry intact rather than a truncated one that would
    fail to parse on every later read.
    """

    root: str | Path
    namespace: str
    ttl_seconds: int | None = None
    memory_entries: int = 512
    stats: CacheStats = field(default_factory=CacheStats)
    _memory: dict[str, tuple[float, object]] = field(default_factory=dict, init=False)

    @property
    def directory(self) -> Path:
        path = Path(self.root) / self.namespace
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _file(self, key: str) -> Path:
        # Two levels of fan-out: a single directory with a hundred thousand entries is
        # slow to list on most filesystems.
        return self.directory / key[:2] / f"{key}.json"

    def _fresh(self, written_at: float) -> bool:
        return self.ttl_seconds is None or (time.time() - written_at) < self.ttl_seconds

    def get(self, key: str):  # noqa: ANN201 - any JSON value
        hit = self._memory.get(key)
        if hit is not None and self._fresh(hit[0]):
            self.stats.hits += 1
            return hit[1]

        file = self._file(key)
        if file.exists():
            try:
                payload = json.loads(file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                # A damaged entry is a miss, never an error: the caller can recompute.
                file.unlink(missing_ok=True)
                self.stats.misses += 1
                return None
            if self._fresh(payload.get("at", 0.0)):
                self._remember(key, payload["at"], payload["value"])
                self.stats.hits += 1
                return payload["value"]
            file.unlink(missing_ok=True)
            self.stats.evictions += 1
        self.stats.misses += 1
        return None

    def set(self, key: str, value) -> None:  # noqa: ANN001 - any JSON value
        written = time.time()
        file = self._file(key)
        file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"at": written, "value": value})
        with tempfile.NamedTemporaryFile(
            "w", dir=file.parent, delete=False, encoding="utf-8"
        ) as handle:
            handle.write(payload)
            temporary = handle.name
        os.replace(temporary, file)
        self._remember(key, written, value)
        self.stats.writes += 1

    def _remember(self, key: str, at: float, value) -> None:  # noqa: ANN001
        if len(self._memory) >= self.memory_entries:
            self._memory.pop(next(iter(self._memory)), None)
        self._memory[key] = (at, value)

    def clear(self) -> int:
        """Drop every entry in this namespace. Returns how many files were removed."""
        self._memory.clear()
        removed = 0
        for file in self.directory.rglob("*.json"):
            file.unlink(missing_ok=True)
            removed += 1
        return removed
