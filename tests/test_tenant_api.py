"""Isolation through the running API, not just in the registry.

A unit test on the registry proves a key maps to a tenant. It does not prove the API
uses that mapping to pick an index. This file asks the question that matters: can a
tenant receive a passage from another tenant's documents?
"""

import json

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from biomed_rag.chunking import chunk_corpus  # noqa: E402
from biomed_rag.config import Settings  # noqa: E402
from biomed_rag.corpus import sample_documents  # noqa: E402
from biomed_rag.embeddings import build_embedder  # noqa: E402
from biomed_rag.stores import ChromaStore  # noqa: E402
from biomed_rag.tenancy import Tenant  # noqa: E402
from biomed_rag.tenancy.registry import key_digest  # noqa: E402
from biomed_rag.web.app import create_app  # noqa: E402

ACME_KEY = "key-for-acme"
GLOBEX_KEY = "key-for-globex"


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    """Two tenants, each holding documents the other does not have."""
    registry = tmp_path / "tenants.json"
    registry.write_text(
        json.dumps(
            {
                "tenants": [
                    {"tenant_id": "acme", "name": "Acme", "keys": [key_digest(ACME_KEY)]},
                    {"tenant_id": "globex", "name": "Globex", "keys": [key_digest(GLOBEX_KEY)]},
                ]
            }
        )
    )
    settings = Settings(
        corpus="chroma",
        chroma_path=str(tmp_path / "store"),
        embeddings="lsa",
        embedding_dimensions=16,
        answerer="extractive",
        multi_tenant=True,
        tenant_registry=str(registry),
    )

    documents = sample_documents()
    split = {"acme": documents[:6], "globex": documents[6:12]}
    for tenant_id, docs in split.items():
        store = ChromaStore(
            path=settings.chroma_path,
            embedder=build_embedder("lsa", dimensions=16),
            collection=Tenant(tenant_id=tenant_id, name=tenant_id).collection,
        )
        store.add(chunk_corpus(docs, settings.chunk_window, settings.chunk_stride))

    monkeypatch.setattr("biomed_rag.web.app.get_settings", lambda: settings)
    return TestClient(create_app()), {k: {d.pmid for d in v} for k, v in split.items()}


def ask(client, key, question="amyloid plaques and cognition"):
    return client.post(
        "/api/ask",
        json={"question": question, "k": 5},
        headers={"Authorization": f"Bearer {key}"},
    )


def test_a_tenant_only_ever_sees_its_own_documents(deployment):
    """The core guarantee. A leak here looks like a perfectly normal answer."""
    client, owned = deployment
    for key, tenant_id in [(ACME_KEY, "acme"), (GLOBEX_KEY, "globex")]:
        response = ask(client, key)
        assert response.status_code == 200
        returned = {p["pmid"] for p in response.json()["answer"]["passages"]}
        assert returned, "the tenant should get some answer"
        assert returned <= owned[tenant_id]
        assert not (returned & owned["globex" if tenant_id == "acme" else "acme"])


@pytest.mark.parametrize("path", ["/api/ask", "/api/compare"])
def test_no_key_means_no_answer(deployment, path):
    client, _ = deployment
    response = client.post(path, json={"question": "anything", "k": 3})
    assert response.status_code == 401
    assert "WWW-Authenticate" in response.headers


def test_a_wrong_key_is_refused(deployment):
    client, _ = deployment
    assert ask(client, "not-a-real-key").status_code == 401


def test_the_overview_is_also_scoped(deployment):
    """Document counts leak corpus size, so the overview needs the same gate."""
    client, owned = deployment
    assert client.get("/api/overview").status_code == 401
    body = client.get("/api/overview", headers={"Authorization": f"Bearer {ACME_KEY}"}).json()
    assert body["corpus"]["documents"] == len(owned["acme"])


def test_health_stays_open_and_says_nothing_worth_having(deployment):
    """Liveness has to work without a key, so it must carry nothing worth having.

    The deployment's model configuration is withheld here: the caller has not
    identified themselves, and it describes other tenants as much as any one of them.
    """
    response = deployment[0].get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "multi_tenant": True}
