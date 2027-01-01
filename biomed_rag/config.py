from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # -- retrieval
    retriever: Literal["bm25", "dense", "hybrid"] = "hybrid"
    embeddings: Literal["lsa", "openai", "sentence-transformers"] = "lsa"
    embedding_model: str = ""
    embedding_dimensions: int = 128
    top_k: int = 5
    chunk_window: int = 2
    chunk_stride: int = 1
    # Index choices, exposed because the benchmark measures what each one is worth.
    index_mesh: bool = True
    use_stemming: bool = True
    max_per_document: int = 2
    # Second stage: rerank the first stage's top candidates. "none" keeps the offline default.
    reranker: Literal["none", "cross-encoder"] = "none"
    reranker_model: str = ""
    rerank_candidates: int = 20

    # -- generation: extractive needs no key and states nothing unsupported.
    answerer: Literal["extractive", "openai", "anthropic", "azure"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    azure_api_key: str = ""
    azure_base_url: str = ""

    # -- corpus and storage
    # "sample" is the bundled corpus the tests and the offline demo run on.
    # "chroma" reads a persisted index built by `biomed-rag ingest`.
    corpus: Literal["sample", "chroma"] = "sample"
    chroma_path: str = ".chroma"
    chroma_collection: str = "passages"
    # Optional. Raises NCBI's rate limit from 3 requests a second to 10.
    pubmed_api_key: str = ""

    # -- tenancy
    # Off by default: a single-tenant deployment needs no keys and no registry.
    # On, every request must carry a key and each tenant reads its own collection.
    multi_tenant: bool = False
    tenant_registry: str = "tenants.json"

    # -- caching
    cache_dir: str = ".cache"
    cache_embeddings: bool = True
    cache_answers: bool = True
    # Answers are cached for this long. Embeddings never expire: the same text under the
    # same model is the same vector, so there is nothing for time to invalidate.
    answer_cache_ttl_seconds: int = 86_400

    # -- evaluation
    groundedness_threshold: float = 0.6


@lru_cache
def get_settings() -> Settings:
    return Settings()
