import pytest

from biomed_rag.assistant import Assistant, build_retrievers
from biomed_rag.chunking import chunk_corpus
from biomed_rag.config import Settings
from biomed_rag.corpus import sample_documents
from biomed_rag.evalset import eval_questions


@pytest.fixture(scope="session")
def documents():
    return sample_documents()


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(retriever="hybrid", embeddings="lsa", answerer="extractive", top_k=5)


@pytest.fixture(scope="session")
def passages(documents, settings):
    return chunk_corpus(documents, settings.chunk_window, settings.chunk_stride)


@pytest.fixture(scope="session")
def retrievers(passages, settings):
    return build_retrievers(passages, settings)


@pytest.fixture(scope="session")
def assistant(settings) -> Assistant:
    return Assistant(settings)


@pytest.fixture(scope="session")
def questions():
    return eval_questions()
