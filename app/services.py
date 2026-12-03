import logging
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from app.agent.graph import AgentDeps, build_graph
from app.config import Settings
from app.llm import LangChainLLM, LLMClient, build_chat_model, build_embeddings
from app.vectorstore import InMemoryStore, PineconeStore, VectorStore

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    embeddings: Embeddings
    llm: LLMClient
    graph: object  # compiled LangGraph


def assemble(settings: Settings, store: VectorStore, embeddings: Embeddings, llm: LLMClient) -> Services:
    deps = AgentDeps(
        store=store,
        embeddings=embeddings,
        llm=llm,
        top_k=settings.retrieval_top_k,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    return Services(settings, store, embeddings, llm, build_graph(deps))


def check_required_keys(s: Settings) -> None:
    missing = []
    if s.llm_provider == "openai" and not s.openai_api_key:
        missing.append("OPENAI_API_KEY")
    if s.llm_provider == "gemini" and not s.google_api_key:
        missing.append("GOOGLE_API_KEY")
    if s.vector_store == "pinecone" and not s.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)} (see .env.example)")


def build_services(s: Settings) -> Services:
    """Fail fast on missing keys; tolerate an unreachable provider (so /health can report it)."""
    check_required_keys(s)
    embeddings = build_embeddings(s)
    llm = LangChainLLM(build_chat_model(s), s.llm_timeout_seconds)

    store: VectorStore
    if s.vector_store == "pinecone":
        store = PineconeStore(s.pinecone_api_key, s.pinecone_index_name, s.pinecone_cloud, s.pinecone_region)
        try:
            # Embed one string to learn the vector size, so the index always matches the model.
            dimension = len(embeddings.embed_query("dimension probe"))
            store.ensure_index(dimension)
        except Exception as exc:
            log.error("Could not prepare the Pinecone index at startup: %s", exc)
    else:
        store = InMemoryStore()
    return assemble(s, store, embeddings, llm)
