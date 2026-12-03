
import asyncio
from dataclasses import dataclass
from typing import Literal

from langchain_core.embeddings import Embeddings
from langgraph.graph import END, START, StateGraph

from app.agent.state import AgentState, initial_state
from app.llm import LLMClient, with_timeout
from app.schemas import AskResponse, Citation, TraceStep
from app.vectorstore import VectorStore

MAX_RETRIES = 1


@dataclass
class AgentDeps:
    store: VectorStore
    embeddings: Embeddings
    llm: LLMClient
    top_k: int = 5
    timeout_seconds: float = 30.0


def step(node: str, detail: str) -> list[TraceStep]:
    """One trace entry. Returned as a list because `trace` is merged with operator.add."""
    return [TraceStep(node=node, detail=detail)]


# ------------------------------------------------------------- the decision -------
def route_after_grade(state: AgentState) -> Literal["answer", "rewrite", "not_found"]:
    """The conditional edge. Pure function of the state, so it is easy to test."""
    if state["relevant_chunks"]:
        return "answer"
    if not state["retrieved_chunks"]:
        # The search returned nothing at all: the tenant has no documents.
        # Rewording cannot help, so skip the retry and save an LLM call.
        return "not_found"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite"
    return "not_found"


# ------------------------------------------------------------------- nodes --------
class AgentNodes:
    def __init__(self, deps: AgentDeps):
        self.d = deps

    async def retrieve(self, state: AgentState) -> dict:
        vector = await with_timeout(
            self.d.embeddings.aembed_query(state["search_query"]), self.d.timeout_seconds, "Embedding"
        )
        chunks = await self.d.store.query(state["tenant_id"], vector, self.d.top_k)
        which = "rewritten query" if state["retry_count"] else "question"
        return {
            "retrieved_chunks": chunks,
            "relevant_chunks": [],
            "trace": step("retrieve", f"{len(chunks)} chunks retrieved for the {which}"),
        }

    async def grade(self, state: AgentState) -> dict:
        chunks = state["retrieved_chunks"]
        if not chunks:
            return {"relevant_chunks": [], "trace": step("grade", "nothing to grade (no chunks retrieved)")}
        # One yes/no LLM call per chunk, all at the same time.
        verdicts = await asyncio.gather(*(self.d.llm.grade(state["question"], c) for c in chunks))
        relevant = [c for c, ok in zip(chunks, verdicts) if ok]
        return {
            "relevant_chunks": relevant,
            "trace": step("grade", f"{len(relevant)} relevant, {len(chunks) - len(relevant)} rejected"),
        }

    async def rewrite(self, state: AgentState) -> dict:
        new_query = await self.d.llm.rewrite(state["question"])
        return {
            "search_query": new_query,
            "retry_count": state["retry_count"] + 1,
            "trace": step("rewrite", f"no relevant chunks; retrying with: {new_query!r}"),
        }

    async def answer(self, state: AgentState) -> dict:
        chunks = state["relevant_chunks"]
        text = await self.d.llm.answer(state["question"], chunks)
        citations = [
            Citation(source=c.source, brand=c.brand, chunk_text=c.text, chunk_id=c.id, score=round(c.score, 4))
            for c in chunks
        ]
        return {
            "answer": text,
            "found_in_corpus": True,
            "citations": citations,
            "trace": step("answer", f"answer generated from {len(chunks)} chunks"),
        }

    async def not_found(self, state: AgentState) -> dict:
        if not state["retrieved_chunks"] and state["retry_count"] == 0:
            msg = (
                f"No documents have been ingested for tenant '{state['tenant_id']}', "
                "so this question cannot be answered from the corpus."
            )
            detail = "tenant has no documents; not in corpus"
        else:
            msg = (
                "The ingested documents do not contain an answer to this question, "
                "so I won't guess. It is not in the corpus."
            )
            detail = f"no relevant chunks after {state['retry_count']} retry; not in corpus"
        return {"answer": msg, "found_in_corpus": False, "citations": [], "trace": step("not_found", detail)}


# ------------------------------------------------------------------- graph --------
def build_graph(deps: AgentDeps):
    nodes = AgentNodes(deps)
    g = StateGraph(AgentState)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("grade", nodes.grade)
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("answer", nodes.answer)
    g.add_node("not_found", nodes.not_found)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        route_after_grade,
        {"answer": "answer", "rewrite": "rewrite", "not_found": "not_found"},
    )
    g.add_edge("rewrite", "retrieve")  # the loop back
    g.add_edge("answer", END)
    g.add_edge("not_found", END)
    return g.compile()


async def run_agent(graph, tenant_id: str, question: str) -> AskResponse:
    final: AgentState = await graph.ainvoke(initial_state(tenant_id, question))
    return AskResponse(
        answer=final["answer"],
        found_in_corpus=final["found_in_corpus"],
        citations=final["citations"],
        trace=final["trace"],
    )
