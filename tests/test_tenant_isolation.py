"""Required test 1: data ingested for tenant A is never returned when tenant B asks."""

from app.schemas import ChunkRecord

ACME_DOC = {
    "text": "Reviewers say Asana's premium plan is pricier than Trello, but its timeline view "
    "and workload features justify the cost for growing teams. " * 5,
    "source": "acme-asana-review",
    "brand": "Asana",
}
GLOBEX_DOC = {
    "text": "Running shoe reviewers praise the cushioning of the Brooks Ghost and say it lasts "
    "about 500 miles before the foam feels flat. " * 5,
    "source": "globex-shoe-review",
    "brand": "Brooks",
}
QUESTION = {"question": "What do reviewers say about Asana's pricing compared to Trello?"}


def test_tenant_without_data_never_sees_another_tenants_chunks(make_client):
    client, _ = make_client()
    assert client.post("/tenants/acme/ingest", json={"documents": [ACME_DOC]}).status_code == 200

    # acme can answer from its own document...
    acme = client.post("/tenants/acme/ask", json=QUESTION).json()
    assert acme["found_in_corpus"] is True
    assert {c["source"] for c in acme["citations"]} == {"acme-asana-review"}

    # ...but globex, with nothing ingested, gets "not in corpus" and no citations.
    globex = client.post("/tenants/globex/ask", json=QUESTION).json()
    assert globex["found_in_corpus"] is False
    assert globex["citations"] == []
    assert globex["trace"][0] == {"node": "retrieve", "detail": "0 chunks retrieved for the question"}
    assert "Asana" not in globex["answer"]


def test_each_tenant_only_retrieves_its_own_documents(make_client):
    client, services = make_client()
    client.post("/tenants/acme/ingest", json={"documents": [ACME_DOC]})
    client.post("/tenants/globex/ingest", json={"documents": [GLOBEX_DOC]})

    # Same question to globex: the FakeLLM grades everything relevant, so if acme's
    # chunks leaked into globex's search they would show up in the citations.
    globex = client.post("/tenants/globex/ask", json=QUESTION).json()
    assert globex["citations"], "globex should get its own chunks back"
    assert all(c["source"] == "globex-shoe-review" for c in globex["citations"])
    assert all("Asana" not in c["chunk_text"] for c in globex["citations"])

    assert client.get("/tenants/acme/stats").json()["vector_count"] > 0
    assert client.get("/tenants/nobody/stats").json()["vector_count"] == 0


async def test_store_drops_a_chunk_whose_metadata_names_another_tenant(make_client):
    """Layer 3: even if a chunk lands in the wrong namespace by mistake, it is not returned."""
    _, services = make_client()
    wrong = ChunkRecord(
        id="leak-0",
        values=[0.1] * 64,
        metadata={"tenant_id": "acme", "doc_id": "leak", "chunk_index": 0, "source": "x", "brand": "x", "text": "x"},
    )
    await services.store.upsert("globex", [wrong])  # simulated bug: acme data in globex's namespace
    assert await services.store.query("globex", [0.1] * 64, top_k=5) == []
