"""The local web demo: the API the UI calls, and the UI served beside it."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from biomed_rag.chunking import chunk_corpus  # noqa: E402
from biomed_rag.config import Settings  # noqa: E402
from biomed_rag.embeddings import build_embedder  # noqa: E402
from biomed_rag.evalset import eval_questions  # noqa: E402
from biomed_rag.records import CorpusError  # noqa: E402
from biomed_rag.web.app import create_app  # noqa: E402
from biomed_rag.web.service import EXAMPLE_QUESTIONS, DemoService  # noqa: E402


@pytest.fixture(scope="module")
def client(settings, documents):
    return TestClient(create_app(DemoService(settings, documents)))


def test_health_reports_offline_mode(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"]["label"] == "Offline mode, no API key"


def test_ui_and_its_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Biomedical RAG assistant" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_overview_carries_problem_changes_and_measured_headline(client):
    body = client.get("/api/overview").json()
    assert body["problem"]
    assert len(body["changes"]) == 3
    head = body["headline"]
    # The full pipeline must beat the baseline it is shown against, or the demo misleads.
    assert head["after"]["recall"] > head["before"]["recall"]
    assert head["after"]["multi_recall"] > head["before"]["multi_recall"]
    assert all(c["recall_gain"] > 0 for c in body["changes"])


def test_every_example_question_is_labelled(client):
    service_questions = client.get("/api/overview").json()["corpus"]["questions"]
    assert service_questions >= 20
    for question in EXAMPLE_QUESTIONS:
        assert client.post("/api/compare", json={"question": question}).json()["labelled"]


def test_compare_shows_the_change_on_a_paraphrased_question(client):
    question = "Does clearing plaques from the brain actually help people think better?"
    body = client.post("/api/compare", json={"question": question, "k": 5}).json()
    assert body["labelled"] and body["kind"] == "paraphrase"
    assert body["after"]["recall"] > body["before"]["recall"]
    assert all(p["relevant"] is not None for p in body["after"]["passages"])
    assert "[PMID" in body["after"]["answer"]


def test_compare_accepts_free_text_without_scoring_relevance(client):
    body = client.post("/api/compare", json={"question": "statins and muscle pain"}).json()
    assert not body["labelled"]
    assert body["after"]["recall"] is None
    assert all(p["relevant"] is None for p in body["after"]["passages"])


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "   "}, {"question": "x", "k": 0}, {"question": "x", "k": 99}],
)
def test_compare_rejects_bad_input(client, payload):
    assert client.post("/api/compare", json=payload).status_code == 422


def test_ask_returns_one_answer_from_the_full_pipeline(client):
    """The UI asks for a single answer, not the side-by-side comparison."""
    question = "Does clearing plaques from the brain actually help people think better?"
    body = client.post("/api/ask", json={"question": question, "k": 5}).json()
    assert "before" not in body and "after" not in body
    answer = body["answer"]
    assert body["labelled"] and body["kind"] == "paraphrase"
    assert "[PMID" in answer["answer"]
    assert answer["sources"]
    # Every cited PMID must be one of the retrieved papers, or a pill would point nowhere.
    retrieved = {p["pmid"] for p in answer["passages"]}
    assert set(answer["sources"]) <= retrieved


def test_ask_matches_the_full_pipeline_side_of_compare(client):
    question = "Does clearing plaques from the brain actually help people think better?"
    asked = client.post("/api/ask", json={"question": question, "k": 5}).json()["answer"]
    after = client.post("/api/compare", json={"question": question, "k": 5}).json()["after"]
    assert asked["answer"] == after["answer"]
    assert asked["sources"] == after["sources"]
    assert asked["recall"] == after["recall"]


def test_ask_accepts_free_text_without_scoring_relevance(client):
    body = client.post("/api/ask", json={"question": "statins and muscle pain"}).json()
    assert not body["labelled"]
    assert body["answer"]["recall"] is None


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "   "}, {"question": "x", "k": 0}, {"question": "x", "k": 99}],
)
def test_ask_rejects_bad_input(client, payload):
    assert client.post("/api/ask", json=payload).status_code == 422


class _Boom:
    """An answerer that fails the way a missing package or a bad key does."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def answer(self, question, hits):  # noqa: ANN001, ANN201, ARG002
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status", "fragment"),
    [
        (
            RuntimeError(
                'The openai package is required. Install it with: pip install ".[openai]"'
            ),
            503,
            "openai package",
        ),
        (ConnectionError("Connection error."), 502, "ConnectionError"),
    ],
)
def test_provider_failure_comes_back_as_json(settings, documents, exc, status, fragment):
    """A failing provider must return JSON, or the browser reports a parse error instead."""
    service = DemoService(settings, documents)
    service.answerer = _Boom(exc)
    local = TestClient(create_app(service))
    res = local.post("/api/ask", json={"question": "plaques and cognition", "k": 3})
    assert res.status_code == status
    assert fragment in res.json()["detail"]


def test_service_reads_a_persisted_store(tmp_path):
    """With CORPUS=chroma the service answers from the store, not the bundled corpus.

    The labelled set describes the bundled corpus, so on a real index it matches nothing.
    Relevance has to come back as None: scoring real papers against those labels would
    report a recall of zero and read as a broken retriever rather than a missing answer key.
    """
    pytest.importorskip("chromadb")
    from biomed_rag.corpus import sample_documents
    from biomed_rag.stores import ChromaStore

    settings = Settings(
        corpus="chroma",
        chroma_path=str(tmp_path / "store"),
        embeddings="lsa",
        embedding_dimensions=16,
        answerer="extractive",
    )
    seeded = ChromaStore(
        path=settings.chroma_path,
        embedder=build_embedder("lsa", dimensions=16),
        collection=settings.chroma_collection,
    )
    seeded.add(chunk_corpus(sample_documents()[:6], settings.chunk_window, settings.chunk_stride))

    service = DemoService(settings)
    assert service.on_store is True
    assert service.questions == {}

    question = eval_questions()[0].question
    result = service.ask(question, k=3)
    assert result.labelled is False
    assert result.answer.recall is None
    assert result.answer.ndcg is None
    assert result.answer.passages


def test_empty_store_explains_how_to_fill_it(tmp_path):
    """An empty store is a setup step the operator has not run, so say which one."""
    pytest.importorskip("chromadb")
    settings = Settings(
        corpus="chroma",
        chroma_path=str(tmp_path / "empty"),
        embeddings="lsa",
        embedding_dimensions=16,
    )
    with pytest.raises(CorpusError, match="ingest"):
        DemoService(settings)


def test_overview_works_on_a_store_and_describes_it_honestly(tmp_path):
    """The regression: /api/overview raised CorpusError with CORPUS=chroma.

    The ablation ran over the service's document list, which is empty on a store, so the
    front page 500'd. Two things have to hold. The measurement must fall back to the
    bundled corpus, because that is where the answer key lives. And the corpus note must
    describe the store: the bundled note says every finding is invented, which would be a
    lie printed underneath real PubMed records.
    """
    pytest.importorskip("chromadb")
    from biomed_rag.corpus import sample_documents
    from biomed_rag.stores import ChromaStore

    settings = Settings(
        corpus="chroma",
        chroma_path=str(tmp_path / "store"),
        embeddings="lsa",
        embedding_dimensions=16,
        answerer="extractive",
    )
    seeded = ChromaStore(
        path=settings.chroma_path,
        embedder=build_embedder("lsa", dimensions=16),
        collection=settings.chroma_collection,
    )
    kept = sample_documents()[:6]
    seeded.add(chunk_corpus(kept, settings.chunk_window, settings.chunk_stride))

    overview = DemoService(settings).overview()

    assert overview["corpus"]["documents"] == len(kept)
    assert "invented" not in overview["corpus"]["note"]
    # The measurement still scores the whole labelled set, not the store's zero labels.
    assert overview["headline"]["questions"] == len(eval_questions())
    assert overview["headline"]["after"]["recall"] > 0
    assert overview["ablation"]
    # The curated examples belong to the bundled corpus. Offering them over a store
    # invites a click that retrieves nothing useful, in front of whoever is watching.
    assert overview["examples"] == []


def test_overview_still_describes_the_bundled_corpus_normally(client):
    """Without a store the note and counts are unchanged."""
    overview = client.get("/api/overview").json()
    assert "invented" in overview["corpus"]["note"]
    assert overview["headline"]["questions"] == len(eval_questions())
