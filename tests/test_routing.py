"""Model routing: which tier answers, and what happens when a provider is down."""

import pytest

from biomed_rag.assistant import build_answerer
from biomed_rag.chunking import chunk_document
from biomed_rag.config import Settings
from biomed_rag.corpus import sample_documents
from biomed_rag.records import Hit
from biomed_rag.routing import ModelRouter, RoutingError, RoutingPolicy, classify


def hits_from(count: int) -> list[Hit]:
    out = []
    for document in sample_documents()[:count]:
        passage = chunk_document(document)[0]
        out.append(Hit(passage=passage, score=0.9, retriever="test"))
    return out


@pytest.mark.parametrize(
    "question",
    [
        "Compare the evidence for and against screening",
        "Does the evidence for this contradict the guidance?",
        "Why does genotype change the outcome?",
        "What is the overall consensus?",
    ],
)
def test_questions_that_weigh_sources_go_deep(question):
    assert classify(question, hits_from(2)).tier == "deep"


@pytest.mark.parametrize(
    "question",
    ["What is abacavir?", "Who wrote the guidance?", "How many patients were enrolled?"],
)
def test_direct_lookups_stay_standard(question):
    assert classify(question, hits_from(2)).tier == "standard"


def test_many_documents_go_deep_whatever_the_wording():
    """The same sentence is a lookup over one document and synthesis over nine."""
    plain = "What is the recommended dose?"
    assert classify(plain, hits_from(2)).tier == "standard"
    assert classify(plain, hits_from(8)).tier == "deep"


def test_the_route_explains_itself():
    route = classify("Compare A and B", hits_from(2))
    assert route.reason


def test_a_pinned_tenant_ignores_the_policy():
    router = ModelRouter(settings=Settings(), build=build_answerer, pinned="extractive")
    route = router.route("Compare everything in depth", hits_from(9))
    assert route.answerer == "extractive"
    assert route.tier == "pinned"


class Broken:
    def __init__(self, error: Exception | None = None):
        self.error = error or ConnectionError("provider unreachable")

    def answer(self, question, hits):  # noqa: ANN001, ARG002
        raise self.error


def test_a_provider_outage_falls_back_rather_than_failing():
    """A provider being down is an availability problem, not a reason to return nothing."""
    router = ModelRouter(
        settings=Settings(answerer="extractive"),
        build=lambda s: Broken() if s.answerer != "extractive" else build_answerer(s),
        policy=RoutingPolicy(
            tiers={"offline": "extractive", "standard": "openai", "deep": "openai"}
        ),
    )
    answer, route = router.answer("Compare the evidence for and against screening", hits_from(3))
    assert answer.text
    assert route.answerer == "extractive"
    # The caller is told it was degraded, so a fallback is never passed off as the
    # model that was asked for.
    assert "failed" in route.reason
    assert [a.ok for a in router.attempts] == [False, True]


def test_when_every_tier_fails_the_error_says_so():
    router = ModelRouter(settings=Settings(), build=lambda s: Broken())
    with pytest.raises(RoutingError, match="Every answerer failed"):
        router.answer("Compare these", hits_from(2))


def test_explain_carries_no_answer_text():
    """The routing trace is meant for logs, so it must not contain tenant content."""
    router = ModelRouter(
        settings=Settings(answerer="extractive"),
        build=lambda s: Broken() if s.answerer != "extractive" else build_answerer(s),
    )
    router.answer("Compare the evidence", hits_from(3))
    for entry in router.explain():
        assert set(entry) == {"tier", "answerer", "ok", "detail"}
