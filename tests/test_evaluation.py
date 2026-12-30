"""Metric arithmetic, checked against values worked out by hand."""

import pytest

from biomed_rag.evaluation import (
    evaluate_retriever,
    ndcg_at_k,
    precision_at_k,
    ranked_pmids,
    recall_at_k,
    reciprocal_rank,
)
from biomed_rag.records import Hit, Passage


def hit(pmid: str, pid: str = "") -> Hit:
    return Hit(
        passage=Passage(passage_id=pid or f"{pmid}:0", pmid=pmid, title="t", text="x"),
        score=1.0,
    )


def test_ranked_pmids_collapses_passages_to_documents():
    hits = [hit("1", "1:0"), hit("1", "1:1"), hit("2", "2:0")]
    # Two passages from one paper are one answer to the reader, not two.
    assert ranked_pmids(hits) == ["1", "2"]


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "expected"),
    [
        (["a", "b", "c"], {"a", "b"}, 3, 1.0),
        (["a", "x", "y"], {"a", "b"}, 3, 0.5),
        (["x", "y", "z"], {"a"}, 3, 0.0),
        (["x", "a"], {"a"}, 1, 0.0),
    ],
)
def test_recall_at_k(ranked, relevant, k, expected):
    assert recall_at_k(ranked, relevant, k) == pytest.approx(expected)


def test_precision_at_k():
    assert precision_at_k(["a", "x", "y", "b"], {"a", "b"}, 4) == pytest.approx(0.5)
    assert precision_at_k(["a"], {"a"}, 0) == 0.0


@pytest.mark.parametrize(
    ("ranked", "expected"),
    [(["a"], 1.0), (["x", "a"], 0.5), (["x", "y", "a"], 1 / 3), (["x"], 0.0)],
)
def test_reciprocal_rank(ranked, expected):
    assert reciprocal_rank(ranked, {"a"}) == pytest.approx(expected)


def test_ndcg_rewards_relevant_documents_near_the_top():
    top = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
    lower = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
    assert top == pytest.approx(1.0)
    assert lower < top
    # Discount at rank 3 is 1/log2(4) = 0.5.
    assert lower == pytest.approx(0.5)


def test_ndcg_is_zero_without_relevant_documents():
    assert ndcg_at_k(["x"], set(), 3) == 0.0
    assert recall_at_k(["x"], set(), 3) == 0.0


def test_evaluate_retriever_breaks_results_down_by_question_kind(retrievers, questions):
    score = evaluate_retriever(retrievers["hybrid"], questions, k=5)
    assert score.questions == len(questions)
    assert 0.0 <= score.recall <= 1.0
    assert set(score.by_kind) == {q.kind for q in questions}
    assert "recall@5" in score.row()


def test_evaluate_retriever_rejects_an_empty_question_set(retrievers):
    with pytest.raises(ValueError):
        evaluate_retriever(retrievers["bm25"], [], k=5)


def test_retrieval_quality_holds_on_the_sample_corpus(retrievers, questions):
    """A regression guard: these are the numbers the README reports."""
    score = evaluate_retriever(retrievers["hybrid"], questions, k=5)
    assert score.recall >= 0.90
    assert score.mrr >= 0.90
    assert score.ndcg >= 0.88
