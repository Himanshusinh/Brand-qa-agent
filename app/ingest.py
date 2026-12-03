"""The ingestion pipeline behind POST /tenants/{tenant_id}/ingest.

   document ─▶ get text (fetch URL or use given text)
            ─▶ doc_id = sha256(url or text)
            ─▶ split into ~400-token chunks with overlap
            ─▶ skip it if the stored copy has the same fingerprint (nothing changed)
            ─▶ embed every chunk (batched; waits and retries on a 429)
            ─▶ delete this doc's old chunks, then upsert "{doc_id}-{i}" into the tenant namespace
"""

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
import trafilatura
from bs4 import BeautifulSoup
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.errors import AppError, LLMRateLimitError, NothingToIngestError, UrlFetchError
from app.llm import with_timeout
from app.schemas import ChunkRecord, DocumentIn, FailedDocument, IngestResponse
from app.vectorstore import VectorStore

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 200  # less than this after extraction = we probably got a cookie wall
USER_AGENT = "Mozilla/5.0 (compatible; BrandQABot/1.0; take-home project)"


@dataclass
class ResolvedDoc:
    doc_id: str
    text: str
    source: str
    brand: str
    url: str | None


# ------------------------------------------------------------------ helpers -------
def normalize_url(url: str) -> str:
    """Same page, same id: drop the #fragment and a trailing slash."""
    return url.split("#", 1)[0].rstrip("/")


def compute_doc_id(doc: DocumentIn) -> str:
    """Stable id: the same URL (or the same text) always hashes to the same id."""
    key = f"url:{normalize_url(str(doc.url))}" if doc.url else f"text:{doc.text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def extract_readable_text(html: str) -> str:
    """trafilatura strips menus, footers and ads; BeautifulSoup is the fallback."""
    text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True)
    if text and len(text) >= MIN_TEXT_CHARS:
        return text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ").split())


async def fetch_text(url: str, client: httpx.AsyncClient) -> str:
    try:
        resp = await client.get(url)
    except httpx.TimeoutException as exc:
        raise UrlFetchError(url, "timed out") from exc
    except httpx.HTTPError as exc:
        raise UrlFetchError(url, f"network error ({type(exc).__name__})") from exc
    if resp.status_code >= 400:
        raise UrlFetchError(url, f"HTTP {resp.status_code}")
    # HTML parsing is CPU work; keep it off the event loop.
    text = await asyncio.to_thread(extract_readable_text, resp.text)
    if len(text) < MIN_TEXT_CHARS:
        raise UrlFetchError(url, "page has no readable article text (JavaScript-only or blocked?)")
    return text


def make_splitter(s: Settings) -> RecursiveCharacterTextSplitter:
    # Tries to split on paragraphs, then lines, then sentences/words, so chunks
    # end at natural boundaries. Overlap keeps a sentence cut at a boundary
    # present in both neighbouring chunks.
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size_chars,
        chunk_overlap=s.chunk_overlap_chars,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def fingerprint(d: "ResolvedDoc", s: Settings) -> str:
    """Everything that decides what we would store for a document. Same fingerprint as the
    stored copy = nothing to do, so a repeat ingest costs no embedding calls."""
    parts = [d.text, d.source, d.brand, str(s.chunk_size_chars), str(s.chunk_overlap_chars), s.embedding_model]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


async def embed_with_rate_limit(embeddings: Embeddings, texts: list[str], s: Settings) -> list[list[float]]:
    """Embed in batches; if the provider answers 429, wait as long as it asks, then retry."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), s.embed_batch_size):
        batch = texts[start : start + s.embed_batch_size]
        for attempt in range(s.embed_max_rate_limit_waits + 1):
            try:
                vectors += await with_timeout(embeddings.aembed_documents(batch), s.llm_timeout_seconds * 2, "Embedding")
                break
            except LLMRateLimitError as exc:
                if attempt == s.embed_max_rate_limit_waits:
                    raise
                wait = min((exc.retry_after or 20) + 1, 70)
                log.warning("Embedding rate-limited; waiting %.0fs before retrying (batch at %d)", wait, start)
                await asyncio.sleep(wait)
    return vectors


# ----------------------------------------------------------------- pipeline -------
async def _resolve(doc: DocumentIn, client: httpx.AsyncClient) -> ResolvedDoc:
    doc_id = compute_doc_id(doc)
    if doc.url:
        url = str(doc.url)
        text = await fetch_text(url, client)
        return ResolvedDoc(doc_id, text, doc.source or url, doc.brand, url)
    return ResolvedDoc(doc_id, doc.text or "", doc.source or f"text-{doc_id[:8]}", doc.brand, None)


async def ingest_documents(
    tenant_id: str,
    documents: list[DocumentIn],
    *,
    store: VectorStore,
    embeddings: Embeddings,
    settings: Settings,
) -> IngestResponse:
    # 1. Get the text of every document, fetching URLs concurrently.
    async with httpx.AsyncClient(
        timeout=settings.fetch_timeout_seconds, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        results = await asyncio.gather(*(_resolve(d, client) for d in documents), return_exceptions=True)

    resolved: dict[str, ResolvedDoc] = {}  # keyed by doc_id: duplicates in one request collapse
    failures: list[FailedDocument] = []
    for doc, res in zip(documents, results):
        if isinstance(res, AppError):
            failures.append(FailedDocument(source=str(doc.url or doc.source), error=res.code, detail=res.detail))
        elif isinstance(res, BaseException):
            raise res
        else:
            resolved[res.doc_id] = res

    if not resolved:
        raise NothingToIngestError("None of the documents could be ingested", [f.model_dump() for f in failures])

    # 2. Skip documents that are already stored exactly as they are now.
    to_write: dict[str, ResolvedDoc] = {}
    unchanged_docs = unchanged_chunks = 0
    for doc_id, d in resolved.items():
        stored = await store.get_metadata(tenant_id, f"{doc_id}-0")
        if stored and stored.get("fingerprint") == fingerprint(d, settings):
            unchanged_docs += 1
            unchanged_chunks += int(stored.get("chunk_count", 0))
        else:
            to_write[doc_id] = d

    # 3. Chunk.
    splitter = make_splitter(settings)
    per_doc_chunks = {doc_id: splitter.split_text(d.text) for doc_id, d in to_write.items()}
    all_texts = [t for chunks in per_doc_chunks.values() for t in chunks]

    # 4. Embed (before touching the store, so a provider failure leaves the old data in place).
    vectors = await embed_with_rate_limit(embeddings, all_texts, settings)

    # 5. Replace each changed document's chunks.
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pos = 0
    total = 0
    replaced = 0
    for doc_id, chunks in per_doc_chunks.items():
        d = resolved[doc_id]
        fp = fingerprint(d, settings)
        records = []
        for i, chunk_text in enumerate(chunks):
            metadata = {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "chunk_index": i,
                "chunk_count": len(chunks),
                "source": d.source,
                "brand": d.brand,
                "text": chunk_text,  # stored so we can cite it without a second lookup
                "fingerprint": fp,
                "ingested_at": now,
            }
            if d.url:
                metadata["url"] = d.url
            records.append(ChunkRecord(id=f"{doc_id}-{i}", values=vectors[pos], metadata=metadata))
            pos += 1
        # Delete first: if the page got shorter, its old extra chunks would otherwise linger.
        removed = await store.delete_document(tenant_id, doc_id)
        await store.upsert(tenant_id, records)
        total += len(records)
        replaced += removed
        log.info("tenant=%s doc=%s chunks=%d (replaced %d)", tenant_id, doc_id[:8], len(records), removed)

    return IngestResponse(
        documents_stored=len(resolved),
        chunks_stored=total,
        chunks_replaced=replaced,
        documents_unchanged=unchanged_docs,
        chunks_unchanged=unchanged_chunks,
        failed_documents=failures,
    )
