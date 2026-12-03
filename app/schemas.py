"""Pydantic models for every request and response body, plus the shared chunk types."""

from typing import Annotated

from pydantic import BaseModel, Field, HttpUrl, model_validator

# A tenant id becomes a Pinecone namespace, so keep it to a safe, boring alphabet.
TENANT_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"


# ---------------------------------------------------------------- ingest ----------
class DocumentIn(BaseModel):
    """One document: either a URL we fetch, or text we were given."""

    url: HttpUrl | None = None
    text: str | None = Field(default=None, min_length=1)
    source: str | None = Field(default=None, description="Label for citations; defaults to the URL")
    brand: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def exactly_one_of_url_or_text(self) -> "DocumentIn":
        if (self.url is None) == (self.text is None):
            raise ValueError("each document needs exactly one of 'url' or 'text'")
        return self


class IngestRequest(BaseModel):
    documents: Annotated[list[DocumentIn], Field(min_length=1, max_length=100)]


class FailedDocument(BaseModel):
    source: str
    error: str
    detail: str


class IngestResponse(BaseModel):
    documents_stored: int
    chunks_stored: int
    chunks_replaced: int = 0  # old chunks of these same docs that were overwritten
    documents_unchanged: int = 0  # already stored with identical content: skipped, nothing re-embedded
    chunks_unchanged: int = 0
    failed_documents: list[FailedDocument] = []


# ------------------------------------------------------------------- ask ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    source: str
    brand: str
    chunk_text: str
    chunk_id: str
    score: float | None = None


class TraceStep(BaseModel):
    node: str
    detail: str


class AskResponse(BaseModel):
    answer: str
    found_in_corpus: bool
    citations: list[Citation]
    trace: list[TraceStep]


# ---------------------------------------------------------------- health ----------
class ComponentHealth(BaseModel):
    ok: bool
    detail: str


class HealthResponse(BaseModel):
    status: str  # "ok" or "degraded"
    vector_db: ComponentHealth
    llm: ComponentHealth


class TenantStats(BaseModel):
    tenant_id: str
    vector_count: int


# ---------------------------------------------------------- internal types --------
class ChunkRecord(BaseModel):
    """What we write to the vector database for one chunk."""

    id: str  # "{doc_id}-{chunk_index}"
    values: list[float]
    metadata: dict


class RetrievedChunk(BaseModel):
    """What comes back from a vector search."""

    id: str
    score: float
    text: str
    source: str
    brand: str
    doc_id: str
    chunk_index: int
    tenant_id: str
