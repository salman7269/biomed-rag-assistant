"""Retrievers, fusion and diversification."""

import pytest

from biomed_rag.embeddings import LsaEmbedder, build_embedder
from biomed_rag.evaluation import ranked_pmids
from biomed_rag.records import Hit, Passage
from biomed_rag.retrieval import BM25Retriever, HybridRetriever
from biomed_rag.retrieval.diversity import diversify


def passage(pid: str, pmid: str, text: str) -> Passage:
    return Passage(passage_id=pid, pmid=pmid, title="t", text=text)


def test_bm25_ranks_the_matching_passage_first(retrievers):
    hits = retrievers["bm25"].search("HLA-B*57:01 abacavir hypersensitivity screening", 3)
    assert hits[0].pmid == "95000213"
    assert hits[0].score > 0


def test_bm25_returns_nothing_for_an_unmatched_query(retrievers):
    assert retrievers["bm25"].search("zzzz qqqq vvvv", 5) == []


def test_bm25_saturates_term_frequency():
    # BM25 must not reward a passage simply for repeating a term many times.
    once = passage("a", "1", "amyloid")
    many = passage("b", "2", "amyloid " * 20)
    retriever = BM25Retriever([once, many])
    scores = retriever.score("amyloid")
    assert scores[1] < 20 * scores[0]


def test_dense_retriever_finds_a_paraphrase(retrievers):
    hits = retrievers["dense"].search("do risk prediction tools work for everyone", 5)
    assert "95000252" in ranked_pmids(hits)


def test_lsa_embedder_produces_unit_vectors(passages):
    texts = [p.indexed() for p in passages]
    matrix = LsaEmbedder(dimensions=32).fit(texts).encode(texts)
    assert matrix.shape == (len(texts), 32)
    norms = (matrix**2).sum(axis=1) ** 0.5
    assert all(abs(n - 1.0) < 1e-6 for n in norms)


def test_lsa_embedder_handles_an_empty_corpus():
    embedder = LsaEmbedder().fit([])
    assert embedder.encode(["anything"]).shape[0] == 1


def test_build_embedder_rejects_an_unknown_backend():
    with pytest.raises(ValueError):
        build_embedder("not-a-backend")


def test_hybrid_fuses_both_retrievers(retrievers):
    hits = retrievers["hybrid"].search("carbapenem resistance in Klebsiella", 3)
    assert hits[0].pmid == "95000231"
    # Reciprocal rank fusion records which retrievers voted for a passage.
    assert any("+" in h.retriever for h in hits)


def test_hybrid_needs_at_least_one_retriever():
    with pytest.raises(ValueError):
        HybridRetriever([])


class StubRetriever:
    """Returns a fixed ranking, so fusion arithmetic can be checked exactly."""

    def __init__(self, name: str, pmids: list[str]) -> None:
        self.name = name
        self.passages = [passage(f"{p}:0", p, "x") for p in pmids]

    def search(self, query: str, k: int = 5, max_per_document: int = 2) -> list[Hit]:
        return [Hit(passage=p, score=1.0, retriever=self.name) for p in self.passages[:k]]


def test_hybrid_scores_follow_reciprocal_rank_fusion():
    a = StubRetriever("a", ["1", "2", "3"])
    b = StubRetriever("b", ["2", "1", "4"])
    hits = HybridRetriever([a, b], k_rrf=60, depth=10).search("q", 4)

    scores = {h.pmid: h.score for h in hits}
    # "1" is rank 1 for a and rank 2 for b; "2" is the reverse. Both get 1/61 + 1/62.
    # Scores are rounded to six decimals when the Hit is built, hence the tolerance.
    assert scores["1"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-6)
    assert scores["2"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-6)
    # "3" and "4" were ranked by one retriever each, at rank 3.
    assert scores["3"] == pytest.approx(1 / 63, abs=1e-6)
    assert scores["4"] == pytest.approx(1 / 63, abs=1e-6)
    # A passage both retrievers found outranks one only a single retriever found.
    assert scores["1"] > scores["3"]


def test_hybrid_records_which_retrievers_voted():
    a = StubRetriever("a", ["1"])
    b = StubRetriever("b", ["1"])
    hit = HybridRetriever([a, b]).search("q", 1)[0]
    assert hit.retriever == "a+b"


def test_diversify_caps_passages_per_document():
    hits = [Hit(passage=passage(f"a{i}", "1", "x"), score=1.0) for i in range(4)]
    hits += [Hit(passage=passage("b0", "2", "y"), score=0.5)]
    kept = diversify(hits, k=3, max_per_document=2)
    assert [h.pmid for h in kept] == ["1", "1", "2"]


def test_diversify_backfills_rather_than_returning_too_few():
    hits = [Hit(passage=passage(f"a{i}", "1", "x"), score=1.0) for i in range(5)]
    kept = diversify(hits, k=4, max_per_document=2)
    assert len(kept) == 4  # only one document exists, so the cap must give way


def test_diversify_rejects_a_zero_cap():
    with pytest.raises(ValueError):
        diversify([], k=3, max_per_document=0)


def test_diversification_widens_document_coverage(retrievers):
    question = "What can hospitals do about antibiotic resistance?"
    capped = ranked_pmids(retrievers["hybrid"].search(question, 5, max_per_document=2))
    uncapped = ranked_pmids(retrievers["hybrid"].search(question, 5, max_per_document=99))
    assert len(capped) >= len(uncapped)


def test_mesh_terms_make_a_topic_word_findable(passages, settings):
    # "immunotherapy" appears only in the MeSH terms, never in an abstract.
    from biomed_rag.text import DEFAULT_ANALYZER

    with_mesh = BM25Retriever(passages, analyzer=DEFAULT_ANALYZER, index_mesh=True)
    without = BM25Retriever(passages, analyzer=DEFAULT_ANALYZER, index_mesh=False)
    assert with_mesh.search("immunotherapy", 3)
    assert not without.search("immunotherapy", 3)
