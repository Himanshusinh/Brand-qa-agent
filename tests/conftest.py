"""Shared test setup: a fake LLM, fake embeddings and the in-memory vector store.

Nothing here touches the network, so `pytest` runs with no API keys at all.
"""

import hashlib
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.main import create_app
from app.schemas import RetrievedChunk
from app.services import Services, assemble
from app.vectorstore import InMemoryStore


class FakeEmbeddings(Embeddings):
    """Bag-of-words hashing: each word bumps one of `size` slots. Texts that share
    words get similar vectors, which is all a test needs. No numpy, no network."""

    def __init__(self, size: int = 64):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.size
        for word in text.lower().split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Stands in for the real LLM. `grade_fn` decides which chunks count as relevant."""

    def __init__(self, grade_fn: Callable[["FakeLLM", str, RetrievedChunk], bool] | None = None):
        self.grade_fn = grade_fn or (lambda llm, q, c: True)
        self.calls = {"grade": 0, "rewrite": 0, "answer": 0}

    async def grade_all(self, question: str, chunks: list[RetrievedChunk]) -> list[bool]:
        return [await self.grade(question, c) for c in chunks]

    async def grade(self, question: str, chunk: RetrievedChunk) -> bool:
        self.calls["grade"] += 1
        return self.grade_fn(self, question, chunk)

    async def rewrite(self, question: str) -> str:
        self.calls["rewrite"] += 1
        return f"rewritten: {question}"

    async def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        self.calls["answer"] += 1
        return "Answer based on " + ", ".join(sorted({c.source for c in chunks}))


def fake_settings(**overrides) -> Settings:
    # _env_file=None: never read a developer's real .env during tests.
    return Settings(_env_file=None, vector_store="memory", llm_timeout_seconds=2, **overrides)


def make_services(llm=None, **settings_overrides) -> Services:
    return assemble(
        fake_settings(**settings_overrides),
        InMemoryStore(),
        FakeEmbeddings(size=64),
        llm or FakeLLM(),
    )


@pytest.fixture
def make_client():
    """Returns a factory: make_client(llm) -> (TestClient, services)."""

    def _make(llm=None, **settings_overrides):
        services = make_services(llm, **settings_overrides)
        return TestClient(create_app(services)), services

    return _make
