"""Extra: the three error cases the brief asks for, plus idempotent ingest."""

from app import ingest as ingest_module
from app.errors import UrlFetchError
from app.llm import with_timeout
from tests.conftest import FakeLLM

DOC = {"text": "Notion is flexible but has a learning curve, reviewers say. " * 8, "source": "notion-1", "brand": "Notion"}


def test_unreachable_url_returns_clear_error(make_client, monkeypatch):
    async def boom(url, client):
        raise UrlFetchError(url, "network error (ConnectError)")

    monkeypatch.setattr(ingest_module, "fetch_text", boom)
    client, _ = make_client()
    resp = client.post("/tenants/acme/ingest", json={"documents": [{"url": "https://down.example/x", "brand": "X"}]})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"] == "nothing_ingested"
    assert body["failed_documents"][0]["error"] == "url_unreachable"


def test_bad_url_next_to_good_text_still_stores_the_good_one(make_client, monkeypatch):
    async def boom(url, client):
        raise UrlFetchError(url, "HTTP 404")

    monkeypatch.setattr(ingest_module, "fetch_text", boom)
    client, _ = make_client()
    resp = client.post(
        "/tenants/acme/ingest", json={"documents": [DOC, {"url": "https://down.example/x", "brand": "X"}]}
    )
    assert resp.status_code == 200
    assert resp.json()["documents_stored"] == 1
    assert resp.json()["failed_documents"][0]["detail"].endswith("HTTP 404")


def test_tenant_with_no_data_says_so(make_client):
    client, _ = make_client()
    body = client.post("/tenants/empty-co/ask", json={"question": "Which CRM is best?"}).json()
    assert body["found_in_corpus"] is False
    assert "No documents have been ingested" in body["answer"]
    assert [t["node"] for t in body["trace"]] == ["retrieve", "grade", "not_found"]


def test_llm_timeout_returns_504(make_client):
    class SlowLLM(FakeLLM):
        async def grade(self, question, chunk):
            import asyncio

            return await with_timeout(asyncio.sleep(5), 0.05, "LLM grading")

    client, _ = make_client(SlowLLM())
    client.post("/tenants/acme/ingest", json={"documents": [DOC]})
    resp = client.post("/tenants/acme/ask", json={"question": "Is Notion hard to learn?"})
    assert resp.status_code == 504
    assert resp.json()["error"] == "llm_timeout"


def test_ingesting_the_same_document_twice_does_not_duplicate(make_client):
    client, _ = make_client()
    first = client.post("/tenants/acme/ingest", json={"documents": [DOC]}).json()
    count_after_first = client.get("/tenants/acme/stats").json()["vector_count"]
    second = client.post("/tenants/acme/ingest", json={"documents": [DOC, DOC]}).json()
    assert second["documents_unchanged"] == 1 and second["chunks_stored"] == 0  # nothing re-embedded
    assert second["chunks_unchanged"] == first["chunks_stored"]
    assert client.get("/tenants/acme/stats").json()["vector_count"] == count_after_first


def test_changed_metadata_rewrites_the_document_in_place(make_client):
    client, _ = make_client()
    first = client.post("/tenants/acme/ingest", json={"documents": [DOC]}).json()
    count = client.get("/tenants/acme/stats").json()["vector_count"]
    second = client.post("/tenants/acme/ingest", json={"documents": [{**DOC, "brand": "Notion Labs"}]}).json()
    assert second["chunks_replaced"] == first["chunks_stored"]  # same ids, overwritten
    assert client.get("/tenants/acme/stats").json()["vector_count"] == count


async def test_embedding_waits_and_retries_after_a_rate_limit(monkeypatch):
    from app import ingest
    from app.errors import LLMRateLimitError
    from tests.conftest import FakeEmbeddings, fake_settings

    calls = {"n": 0}

    class FlakyEmbeddings(FakeEmbeddings):
        async def aembed_documents(self, texts):
            calls["n"] += 1
            if calls["n"] == 1:
                raise LLMRateLimitError("429", retry_after=0.0)
            return self.embed_documents(texts)

    async def no_sleep(_):
        return None

    monkeypatch.setattr(ingest.asyncio, "sleep", no_sleep)
    vectors = await ingest.embed_with_rate_limit(FlakyEmbeddings(), ["a b", "c d"], fake_settings())
    assert len(vectors) == 2 and calls["n"] == 2


def test_invalid_tenant_id_is_rejected(make_client):
    client, _ = make_client()
    assert client.post("/tenants/ACME!!/ask", json={"question": "hello there"}).status_code == 422
