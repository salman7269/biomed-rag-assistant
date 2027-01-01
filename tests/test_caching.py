"""Caches, and the invalidation rules that make them safe."""

import time

import numpy as np
import pytest

from biomed_rag.caching import AnswerCache, DiskCache, EmbeddingCache
from biomed_rag.embeddings import LsaEmbedder


@pytest.fixture
def fitted():
    embedder = LsaEmbedder(dimensions=16)
    embedder.fit(["alpha beta gamma", "delta epsilon", "beta delta"])
    return embedder


def test_a_repeated_text_is_not_embedded_twice(tmp_path, fitted):
    cache = EmbeddingCache(fitted, root=str(tmp_path), tenant="acme")
    first = cache.encode(["alpha beta", "delta epsilon"])
    assert cache.cache.stats.misses == 2
    second = cache.encode(["alpha beta", "delta epsilon"])
    assert cache.cache.stats.hits == 2
    assert np.allclose(first, second)


def test_a_partial_hit_only_computes_what_is_missing(tmp_path, fitted):
    cache = EmbeddingCache(fitted, root=str(tmp_path), tenant="acme")
    cache.encode(["alpha beta"])
    cache.cache.stats.hits = cache.cache.stats.misses = 0
    vectors = cache.encode(["alpha beta", "brand new text"])
    assert cache.cache.stats.hits == 1
    assert cache.cache.stats.misses == 1
    assert vectors.shape[0] == 2


def test_vectors_are_returned_in_the_order_asked_for(tmp_path, fitted):
    """A cache that returns hits first would silently reorder the caller's passages."""
    cache = EmbeddingCache(fitted, root=str(tmp_path), tenant="acme")
    cache.encode(["beta delta"])
    texts = ["alpha beta", "beta delta", "delta epsilon"]
    cached = cache.encode(texts)
    assert np.allclose(cached, np.asarray(fitted.encode(texts), dtype=np.float64))


def test_a_different_model_does_not_reuse_the_old_vectors(tmp_path, fitted):
    """Vectors from another encoder are not comparable, so the key carries the model."""
    first = EmbeddingCache(fitted, root=str(tmp_path), tenant="acme")
    first.encode(["alpha beta"])

    wider = LsaEmbedder(dimensions=8)
    wider.fit(["alpha beta gamma", "delta epsilon", "beta delta"])
    second = EmbeddingCache(wider, root=str(tmp_path), tenant="acme")
    second.encode(["alpha beta"])
    assert second.cache.stats.misses == 1


def test_tenants_do_not_share_cached_vectors(tmp_path, fitted):
    acme = EmbeddingCache(fitted, root=str(tmp_path), tenant="acme")
    globex = EmbeddingCache(fitted, root=str(tmp_path), tenant="globex")
    acme.encode(["alpha beta"])
    globex.encode(["alpha beta"])
    assert globex.cache.stats.misses == 1


def test_changing_the_index_changes_the_answer_key():
    """The bug this prevents: ingest new documents, keep serving the old answer.

    The retrieved passage ids stand in for the state of the index. If ingestion changed
    what comes back, the key changes with it and the stale answer is never served.
    """
    before = AnswerCache.key("same question", ["p1", "p2"], "gpt")
    after = AnswerCache.key("same question", ["p1", "p9"], "gpt")
    assert before != after


def test_reordered_passages_are_a_different_answer():
    a = AnswerCache.key("q", ["p1", "p2"], "gpt")
    b = AnswerCache.key("q", ["p2", "p1"], "gpt")
    assert a != b


def test_the_model_and_prompt_are_part_of_the_key():
    base = AnswerCache.key("q", ["p1"], "gpt", "v1")
    assert base != AnswerCache.key("q", ["p1"], "claude", "v1")
    assert base != AnswerCache.key("q", ["p1"], "gpt", "v2")


def test_questions_differing_only_in_case_or_space_share_an_entry():
    assert AnswerCache.key("  Does It Work? ", ["p"], "m") == AnswerCache.key(
        "does it work?", ["p"], "m"
    )


def test_an_expired_answer_is_not_served(tmp_path):
    cache = AnswerCache(root=str(tmp_path), tenant="acme", ttl_seconds=1)
    cache.set("q", ["p1"], "gpt", {"text": "old"})
    assert cache.get("q", ["p1"], "gpt")["text"] == "old"
    time.sleep(1.1)
    assert cache.get("q", ["p1"], "gpt") is None


def test_a_damaged_entry_is_a_miss_rather_than_a_crash(tmp_path):
    """A half-written file must not take the system down on every later read."""
    cache = DiskCache(root=str(tmp_path), namespace="answers")
    cache.set("abc123", {"value": 1})
    broken = cache._file("abc123")
    broken.write_text("{not json")
    cache._memory.clear()
    assert cache.get("abc123") is None
    assert not broken.exists()


def test_clearing_removes_every_entry(tmp_path):
    cache = DiskCache(root=str(tmp_path), namespace="answers")
    for i in range(5):
        cache.set(f"key{i:02d}", {"i": i})
    assert cache.clear() == 5
    assert cache.get("key01") is None
