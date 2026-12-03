"""The service starts without an LLM key and explains what is missing."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services import build_services


def test_starts_without_llm_key_and_returns_clear_503():
    settings = Settings(_env_file=None, vector_store="memory", openai_api_key=None)
    client = TestClient(create_app(build_services(settings)))

    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["vector_db"]["ok"] is True
    assert health["llm"]["ok"] is False and "OPENAI_API_KEY" in health["llm"]["detail"]

    for path, body in [
        ("/tenants/acme/ask", {"question": "Is Trello free?"}),
        ("/tenants/acme/ingest", {"documents": [{"text": "Trello is free for small teams.", "brand": "Trello"}]}),
    ]:
        resp = client.post(path, json=body)
        assert resp.status_code == 503
        assert resp.json()["error"] == "llm_not_configured"
