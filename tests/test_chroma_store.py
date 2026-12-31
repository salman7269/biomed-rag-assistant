"""The persistent store: it must survive a restart and behave like the in-memory index."""

import numpy as np
import pytest

pytest.importorskip("chromadb")

from biomed_rag.chunking import chunk_document  # noqa: E402
from biomed_rag.embeddings import LsaEmbedder  # noqa: E402
from biomed_rag.stores import ChromaStore  # noqa: E402


@pytest.fixture
def passages(documents):
    out = []
    for document in documents:
        out.extend(chunk_document(document))
    return out


def open_store(path, index_mesh: bool = True) -> ChromaStore:
    return ChromaStore(path=path, embedder=LsaEmbedder(dimensions=64), index_mesh=index_mesh)


def test_add_then_search_returns_stored_passages(tmp_path, passages):
    store = open_store(tmp_path / "db")
    assert store.is_empty
    added = store.add(passages)
    assert added == len(passages)
    assert len(store) == len(passages)

    hits = store.search("amyloid plaque clearance and cognition", k=5)
    assert hits and len(hits) <= 5
    assert all(h.passage.text for h in hits)
    assert all(h.retriever == "chroma" for h in hits)
    # Scores are similarities, so a closer passage must score higher than a further one.
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_index_survives_reopening(tmp_path, passages):
    path = tmp_path / "db"
    open_store(path).add(passages)

    reopened = open_store(path)
    assert len(reopened) == len(passages)
    assert reopened.search("checkpoint blockade in melanoma", k=3)


def test_adding_twice_stores_each_passage_once(tmp_path, passages):
    store = open_store(tmp_path / "db")
    store.add(passages)
    again = store.add(passages)
    assert again == 0
    assert len(store) == len(passages)


def test_round_trip_keeps_every_field(tmp_path, passages):
    store = open_store(tmp_path / "db")
    store.add(passages)
    by_id = {p.passage_id: p for p in store.passages}
    assert set(by_id) == {p.passage_id for p in passages}

    original = passages[0]
    restored = by_id[original.passage_id]
    assert restored.model_dump() == original.model_dump()
    # MeSH terms are a list, which Chroma cannot store as metadata; check they survive.
    with_mesh = next((p for p in passages if p.mesh), None)
    if with_mesh is not None:
        assert by_id[with_mesh.passage_id].mesh == with_mesh.mesh


def test_search_caps_passages_from_one_paper(tmp_path, passages):
    store = open_store(tmp_path / "db")
    store.add(passages)
    hits = store.search("amyloid", k=6, max_per_document=1)
    pmids = [h.pmid for h in hits]
    assert len(pmids) == len(set(pmids))


def test_empty_store_and_blank_query_return_nothing(tmp_path, passages):
    store = open_store(tmp_path / "db")
    assert store.search("anything", k=3) == []
    store.add(passages)
    assert store.search("   ", k=3) == []


def test_reset_empties_the_collection(tmp_path, passages):
    store = open_store(tmp_path / "db")
    store.add(passages)
    store.reset()
    assert store.is_empty
    assert store.add(passages) == len(passages)


def test_batching_stores_every_passage(tmp_path, passages):
    """A small batch size must not drop or duplicate anything."""
    store = open_store(tmp_path / "db")
    store.add(passages, batch_size=7)
    assert len(store) == len(passages)


def test_a_mismatched_embedder_is_rejected(tmp_path, passages):
    class Broken(LsaEmbedder):
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts) - 1, 4)) if len(texts) > 1 else np.zeros((1, 4))

    store = ChromaStore(path=tmp_path / "db", embedder=Broken(dimensions=8))
    with pytest.raises(Exception, match="vectors"):
        store.add(passages, batch_size=16)


def test_reopened_store_returns_identical_results(tmp_path, passages):
    """The encoder that answers a query must be the one that wrote the vectors.

    A corpus-fitted encoder rebuilt from scratch lands on a different latent basis, so
    the scores would be meaningless rather than merely different. Reopening must restore
    the fitted state, not refit.
    """
    path = tmp_path / "db"
    first = open_store(path)
    first.add(passages)
    before = first.search("amyloid plaque clearance and cognition", k=5)

    after = open_store(path).search("amyloid plaque clearance and cognition", k=5)
    assert [h.passage.passage_id for h in before] == [h.passage.passage_id for h in after]
    for a, b in zip(before, after, strict=True):
        assert a.score == pytest.approx(b.score, abs=1e-9)


def test_state_from_a_different_embedder_is_refused(tmp_path, passages):
    """Querying with an encoder that did not write the vectors must fail loudly."""
    store = open_store(tmp_path / "db")
    store.add(passages)
    state = store.embedder.state_dict()
    state["name"] = "something-else"
    with pytest.raises(ValueError, match="Re-index"):
        LsaEmbedder(dimensions=64).load_state(state)


def test_assistant_answers_from_the_store_not_the_bundled_corpus(tmp_path, documents):
    """CORPUS=chroma must reach the CLI too, not only the web service.

    The regression this guards: Assistant loaded the sample corpus unconditionally, so
    `biomed-rag ask` cited bundled papers while claiming to answer from an ingested
    store. Wrong sources with a confident answer is the worst failure this system has.
    """
    from biomed_rag.assistant import Assistant
    from biomed_rag.config import Settings

    settings = Settings(
        corpus="chroma",
        chroma_path=str(tmp_path / "db"),
        embeddings="lsa",
        embedding_dimensions=32,
        answerer="extractive",
    )
    only = documents[:2]
    store = ChromaStore(
        path=settings.chroma_path,
        embedder=LsaEmbedder(dimensions=32),
        collection=settings.chroma_collection,
    )
    store.add([p for d in only for p in chunk_document(d)])

    assistant = Assistant(settings)
    assert assistant.on_store is True

    stored_pmids = {d.pmid for d in only}
    hits = assistant.ask("amyloid plaques and cognition", k=3).answer.hits
    assert hits
    assert {h.pmid for h in hits} <= stored_pmids
