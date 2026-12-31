"""Second-stage reranking, tested with stand-in rerankers so no model is downloaded."""

import pytest

from biomed_rag.assistant import Assistant, with_reranker
from biomed_rag.benchmark import run_benchmark
from biomed_rag.retrieval import HybridRetriever, RerankingRetriever, build_reranker
from biomed_rag.retrieval.rerank import reranker_input


class FlatReranker:
    name = "flat"

    def score(self, query, passages):
        return [0.0 for _ in passages]


class PreferPmids:
    """Scores the listed papers above everything else, like a reranker that knows the answer."""

    name = "prefer"

    def __init__(self, pmids):
        self.pmids = set(pmids)

    def score(self, query, passages):
        return [1.0 if p.pmid in self.pmids else 0.0 for p in passages]


class Broken:
    name = "broken"

    def score(self, query, passages):
        return [1.0]


QUESTION = "Does clearing plaques from the brain actually help people think better?"


def test_flat_reranker_keeps_the_first_stage_order(retrievers):
    base = retrievers["hybrid"]
    reranked = RerankingRetriever(base, FlatReranker(), candidates=20)
    assert [h.passage.passage_id for h in reranked.search(QUESTION, 5, 2)] == [
        h.passage.passage_id for h in base.search(QUESTION, 5, 2)
    ]


def test_reranker_can_lift_a_paper_from_deep_in_the_candidates(retrievers):
    base = retrievers["hybrid"]
    deep = base.search(QUESTION, 20, 20)[-1].pmid
    hits = RerankingRetriever(base, PreferPmids([deep]), candidates=20).search(QUESTION, 5, 2)
    assert hits[0].pmid == deep
    assert hits[0].retriever.endswith("+rerank")


def test_per_document_cap_applies_after_reranking(retrievers):
    base = retrievers["hybrid"]
    top = base.search(QUESTION, 20, 20)[0].pmid
    hits = RerankingRetriever(base, PreferPmids([top]), candidates=20).search(QUESTION, 5, 2)
    assert sum(h.pmid == top for h in hits) <= 2
    assert len(hits) == 5


def test_reranker_sees_the_title_for_context(passages):
    text = reranker_input(passages[0])
    assert text.startswith(passages[0].title) and passages[0].text in text


def test_mismatched_scores_are_an_error(retrievers):
    with pytest.raises(RuntimeError):
        RerankingRetriever(retrievers["hybrid"], Broken()).search(QUESTION, 5, 2)


def test_candidates_must_be_positive(retrievers):
    with pytest.raises(ValueError):
        RerankingRetriever(retrievers["hybrid"], FlatReranker(), candidates=0)


def test_no_reranker_by_default(settings, retrievers):
    assert settings.reranker == "none"
    assert build_reranker("none") is None
    assert with_reranker(retrievers["hybrid"], settings) is retrievers["hybrid"]
    with pytest.raises(ValueError):
        build_reranker("nonsense")


def test_assistant_uses_an_injected_reranker(settings, documents):
    assistant = Assistant(settings, documents, reranker=FlatReranker())
    assert isinstance(assistant.retriever, RerankingRetriever)
    assert isinstance(Assistant(settings, documents).retriever, HybridRetriever)


def test_benchmark_adds_a_reranked_row(settings, documents, questions):
    benchmark = run_benchmark(settings, documents, questions, k=5, reranker=FlatReranker())
    names = [s.retriever for s in benchmark.scores]
    assert names == ["bm25", "dense", "hybrid", "hybrid+rerank"]
    # A flat reranker must not change the score: it keeps the first stage's order.
    assert benchmark.scores[3].recall == benchmark.scores[2].recall
    assert "hybrid+rerank" in benchmark.table()


def test_demo_reports_the_reranker_as_a_fourth_change(settings, documents):
    pytest.importorskip("fastapi")
    from biomed_rag.web.service import DemoService

    service = DemoService(settings, documents, reranker=PreferPmids(["95000221"]))
    overview = service.overview()
    assert overview["mode"]["label"] == "Local reranker, no API key"
    assert len(overview["changes"]) == 4
    after = service.compare(QUESTION, 5).after
    assert after.passages[0].pmid == "95000221"
    assert "reranked" in after.description
