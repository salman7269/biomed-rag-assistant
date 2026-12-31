"""The assistant: index the corpus, retrieve, answer, and score the answer."""

from __future__ import annotations

from pydantic import BaseModel

from .chunking import chunk_corpus
from .config import Settings
from .corpus import sample_documents
from .embeddings import build_embedder
from .evaluation import AnswerScore, score_answer
from .generation import Answer, ExtractiveAnswerer, LLMAnswerer
from .records import CorpusError, Document, Passage
from .retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankingRetriever,
    build_reranker,
)
from .text import Analyzer


class AssistantResult(BaseModel):
    answer: Answer
    score: AnswerScore


def build_retrievers(passages: list[Passage], settings: Settings) -> dict[str, object]:
    """All three retrievers over one passage set, so they can be compared like for like."""
    if not passages:
        raise CorpusError("Cannot build an index over an empty passage set.")
    analyzer = Analyzer(apply_stem=settings.use_stemming)
    bm25 = BM25Retriever(passages, analyzer=analyzer, index_mesh=settings.index_mesh)
    dense = DenseRetriever(
        passages,
        build_embedder(
            settings.embeddings,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            analyzer=analyzer,
        ),
        index_mesh=settings.index_mesh,
    )
    return {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}


def open_store(settings: Settings):  # noqa: ANN201 - ChromaStore, imported lazily
    """Open the persisted vector store named by the settings."""
    from .stores import ChromaStore

    analyzer = Analyzer(apply_stem=settings.use_stemming)
    return ChromaStore(
        path=settings.chroma_path,
        embedder=build_embedder(
            settings.embeddings,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            analyzer=analyzer,
        ),
        collection=settings.chroma_collection,
        index_mesh=settings.index_mesh,
    )


def retrievers_over_store(store, settings: Settings) -> dict[str, object]:  # noqa: ANN001
    """The same three retrievers, with the dense side served from the persisted store.

    The lexical index is still built in memory from the stored passages. BM25 postings are
    small next to the vectors, and keeping them here means the hybrid fusion, the per-paper
    cap and the ablation behave exactly as they do on the in-memory path. Only the vectors,
    which are the expensive part to rebuild, come off disk.
    """
    passages = store.passages
    if not passages:
        raise CorpusError(
            f"The store at {settings.chroma_path} is empty. "
            'Build it first, for example: biomed-rag ingest --query "your topic"'
        )
    analyzer = Analyzer(apply_stem=settings.use_stemming)
    bm25 = BM25Retriever(passages, analyzer=analyzer, index_mesh=settings.index_mesh)
    return {"bm25": bm25, "dense": store, "hybrid": HybridRetriever([bm25, store])}


def with_reranker(retriever, settings: Settings, reranker=None):  # noqa: ANN001, ANN201
    """Wrap a first-stage retriever in the configured reranker, or return it unchanged."""
    reranker = reranker or build_reranker(settings.reranker, settings.reranker_model)
    if reranker is None:
        return retriever
    return RerankingRetriever(retriever, reranker, settings.rerank_candidates)


def build_answerer(settings: Settings):  # noqa: ANN201 - either answerer class
    if settings.answerer == "extractive":
        return ExtractiveAnswerer()
    if settings.answerer == "anthropic":
        return LLMAnswerer("anthropic", settings.llm_model, settings.anthropic_api_key)
    if settings.answerer == "azure":
        if not settings.azure_base_url:
            raise ValueError(
                "AZURE_BASE_URL is required, e.g. https://<resource>.openai.azure.com/openai/v1/"
            )
        return LLMAnswerer(
            "openai", settings.llm_model, settings.azure_api_key, settings.azure_base_url
        )
    return LLMAnswerer("openai", settings.llm_model, settings.openai_api_key)


class Assistant:
    """Indexes a document set once and answers questions against it."""

    def __init__(
        self, settings: Settings, documents: list[Document] | None = None, reranker=None
    ) -> None:  # noqa: ANN001
        self.settings = settings
        # An explicit document set always wins, so the tests and the benchmark can pin
        # the corpus they measure against. Otherwise CORPUS decides where passages
        # come from: the bundled sample set, or a store built by `biomed-rag ingest`.
        self.on_store = documents is None and settings.corpus == "chroma"
        self.store = open_store(settings) if self.on_store else None
        if self.store is not None:
            self.documents = []
            self.retrievers = retrievers_over_store(self.store, settings)
            self.passages = self.store.passages
        else:
            self.documents = documents if documents is not None else sample_documents()
            self.passages = chunk_corpus(
                self.documents, settings.chunk_window, settings.chunk_stride
            )
            self.retrievers = build_retrievers(self.passages, settings)
        self._retriever = with_reranker(self.retrievers[settings.retriever], settings, reranker)
        self.answerer = build_answerer(settings)

    @property
    def retriever(self):  # noqa: ANN201 - one of the retriever classes
        return self._retriever

    def ask(self, question: str, k: int | None = None) -> AssistantResult:
        if not question.strip():
            raise ValueError("The question is empty.")
        hits = self.retriever.search(
            question, k or self.settings.top_k, self.settings.max_per_document
        )
        answer = self.answerer.answer(question, hits)
        return AssistantResult(
            answer=answer,
            score=score_answer(answer, self.settings.groundedness_threshold),
        )
