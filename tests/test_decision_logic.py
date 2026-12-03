"""Required test 2: the conditional edge.

relevant chunks -> answer; no relevant chunks -> retry; no relevant chunks after retry -> not found.
"""

import pytest

from app.agent.graph import route_after_grade, run_agent
from app.agent.state import initial_state
from app.ingest import ingest_documents
from app.schemas import DocumentIn, RetrievedChunk
from tests.conftest import FakeLLM, make_services

CHUNK = RetrievedChunk(
    id="d-0", score=0.9, text="Trello is free for small teams.", source="s", brand="Trello",
    doc_id="d", chunk_index=0, tenant_id="acme",
)


# ---------------------------------------------------- the routing function alone ---
@pytest.mark.parametrize(
    ("retrieved", "relevant", "retry_count", "expected"),
    [
        ([CHUNK], [CHUNK], 0, "answer"),     # relevant chunks found
        ([CHUNK], [CHUNK], 1, "answer"),     # ...also after a retry
        ([CHUNK], [], 0, "rewrite"),         # nothing relevant, no retry yet -> retry
        ([CHUNK], [], 1, "not_found"),       # nothing relevant after retry -> give up
        ([], [], 0, "not_found"),            # empty tenant -> no point retrying
    ],
)
def test_route_after_grade(retrieved, relevant, retry_count, expected):
    state = initial_state("acme", "q")
    state.update(retrieved_chunks=retrieved, relevant_chunks=relevant, retry_count=retry_count)
    assert route_after_grade(state) == expected


# ----------------------------------------------------- the whole graph, end to end -
async def run(llm: FakeLLM):
    services = make_services(llm)
    doc = DocumentIn(text="Trello is free for small teams and Asana costs more. " * 10, source="pm-review", brand="Trello")
    await ingest_documents("acme", [doc], store=services.store, embeddings=services.embeddings, settings=services.settings)
    result = await run_agent(services.graph, "acme", "Is Trello cheaper than Asana?")
    return result, [t.node for t in result.trace]


async def test_relevant_chunks_go_straight_to_answer():
    llm = FakeLLM(grade_fn=lambda llm, q, c: True)
    result, path = await run(llm)
    assert path == ["retrieve", "grade", "answer"]
    assert result.found_in_corpus is True
    assert result.citations
    assert llm.calls["rewrite"] == 0


async def test_no_relevant_chunks_retries_once_then_gives_up():
    llm = FakeLLM(grade_fn=lambda llm, q, c: False)
    result, path = await run(llm)
    assert path == ["retrieve", "grade", "rewrite", "retrieve", "grade", "not_found"]
    assert result.found_in_corpus is False
    assert result.citations == []
    assert llm.calls == {"grade": llm.calls["grade"], "rewrite": 1, "answer": 0}  # never asked to answer


async def test_retry_that_finds_relevant_chunks_then_answers():
    # Nothing is relevant until the question has been rewritten once.
    llm = FakeLLM(grade_fn=lambda llm, q, c: llm.calls["rewrite"] > 0)
    result, path = await run(llm)
    assert path == ["retrieve", "grade", "rewrite", "retrieve", "grade", "answer"]
    assert result.found_in_corpus is True


# ------------------------------------------------------------- batch grading ------
async def test_batch_grading_maps_chunk_numbers_back_to_verdicts():
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI

    from app.llm import BatchGradeResult, LangChainLLM

    llm = LangChainLLM(ChatOpenAI(model="gpt-4.1-mini", api_key="sk-test"), timeout_seconds=5, grade_mode="batch")
    llm._batch_grader = RunnableLambda(lambda _: BatchGradeResult(relevant_chunks=[2, 3, 99]))
    verdicts = await llm.grade_all("q", [CHUNK, CHUNK, CHUNK, CHUNK])
    assert verdicts == [False, True, True, False]  # unknown number 99 is ignored
