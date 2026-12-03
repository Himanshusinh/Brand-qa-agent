"""All configuration comes from environment variables (or a local .env file).

Nothing secret is hard-coded. `get_settings()` is cached so the .env file is
read once per process.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM + embeddings (OpenAI) ----------------------------------------------------
    openai_api_key: str | None = None
    llm_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2  # retried with backoff, e.g. after a 429 rate-limit reply
    # per_chunk = one grading call per chunk (the brief's design).
    # batch     = all chunks graded in one call; cheaper, for tight rate limits or budgets.
    grade_mode: Literal["per_chunk", "batch"] = "per_chunk"

    # --- Vector database ----------------------------------------------------------
    # "pinecone" for real use; "memory" runs everything in-process (no account needed,
    # data is lost on restart). Tests always use the in-memory store.
    vector_store: Literal["pinecone", "memory"] = "pinecone"
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "brand-qa"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- RAG knobs ----------------------------------------------------------------
    # ~4 characters per English token, so 1600 chars ≈ 400 tokens ≈ 300 words.
    chunk_size_chars: int = 1600
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 5
    # Texts per embedding request. On a 429 (rate limit) the ingest waits for the time
    # the provider asks and tries again.
    embed_batch_size: int = 90
    embed_max_rate_limit_waits: int = 3
    fetch_timeout_seconds: float = 15.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
