
import operator
from typing import Annotated, TypedDict

from app.schemas import Citation, RetrievedChunk, TraceStep


class AgentState(TypedDict):
    tenant_id: str
    question: str  # the user's original question (used for grading and answering)
    search_query: str  # what we embed; starts as the question, replaced by a rewrite
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    retry_count: int
    answer: str
    found_in_corpus: bool
    citations: list[Citation]
    trace: Annotated[list[TraceStep], operator.add]


def initial_state(tenant_id: str, question: str) -> AgentState:
    return AgentState(
        tenant_id=tenant_id,
        question=question,
        search_query=question,
        retrieved_chunks=[],
        relevant_chunks=[],
        retry_count=0,
        answer="",
        found_in_corpus=False,
        citations=[],
        trace=[],
    )
