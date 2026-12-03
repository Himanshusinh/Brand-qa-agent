"""Vector storage behind one small interface, with two implementations.

* PineconeStore  - the real one.
* InMemoryStore  - same behaviour in a Python dict; used by the tests and by
                   VECTOR_STORE=memory for running without a Pinecone account.

TENANT ISOLATION lives here, in three layers:
  1. Every read and write goes to the namespace named after the tenant.
  2. Every query also carries a metadata filter tenant_id == <tenant>.
  3. Every result is checked again in Python before it leaves this module.
Any one layer is enough on its own; together, a bug in one cannot leak data.
"""

import asyncio
import logging
import math
from typing import Protocol

from app.errors import VectorStoreError
from app.schemas import ChunkRecord, RetrievedChunk

log = logging.getLogger(__name__)

UPSERT_BATCH = 100


class VectorStore(Protocol):
    async def upsert(self, tenant_id: str, records: list[ChunkRecord]) -> None: ...
    async def delete_document(self, tenant_id: str, doc_id: str) -> int: ...
    async def query(self, tenant_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]: ...
    async def get_metadata(self, tenant_id: str, vector_id: str) -> dict | None: ...
    async def count(self, tenant_id: str) -> int: ...
    async def ping(self) -> str: ...


def _to_chunk(tenant_id: str, vector_id: str, score: float, md: dict) -> RetrievedChunk | None:
    """Turn a raw match into a RetrievedChunk, dropping it if it belongs to another tenant."""
    if md.get("tenant_id") != tenant_id:  # layer 3: never trust, always verify
        log.error("Dropped chunk %s: tenant %r != %r", vector_id, md.get("tenant_id"), tenant_id)
        return None
    return RetrievedChunk(
        id=vector_id,
        score=float(score),
        text=md.get("text", ""),
        source=md.get("source", ""),
        brand=md.get("brand", ""),
        doc_id=md.get("doc_id", ""),
        chunk_index=int(md.get("chunk_index", 0)),
        tenant_id=md["tenant_id"],
    )


# ------------------------------------------------------------------ Pinecone ------
class PineconeStore:
    """The Pinecone SDK is synchronous, so each call runs in a worker thread
    (asyncio.to_thread). The event loop stays free to serve other requests."""

    def __init__(self, api_key: str, index_name: str, cloud: str, region: str):
        from pinecone import Pinecone

        self._pc = Pinecone(api_key=api_key)
        self._index_name = index_name
        self._cloud = cloud
        self._region = region
        self._index = None

    def ensure_index(self, dimension: int) -> None:
        """Create the serverless index on first run; check the dimension otherwise."""
        from pinecone import ServerlessSpec

        if not self._pc.has_index(self._index_name):
            log.info("Creating Pinecone index %s (dim=%d)", self._index_name, dimension)
            self._pc.create_index(
                name=self._index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
            )
        else:
            existing = self._pc.describe_index(self._index_name).dimension
            if existing != dimension:
                raise VectorStoreError(
                    f"Index '{self._index_name}' has dimension {existing} but the embedding "
                    f"model produces {dimension}. Use another PINECONE_INDEX_NAME."
                )
        self._index = self._pc.Index(self._index_name)

    @property
    def index(self):
        if self._index is None:
            self._index = self._pc.Index(self._index_name)
        return self._index

    async def _run(self, fn, *args, **kwargs):
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except VectorStoreError:
            raise
        except Exception as exc:  # network, auth, quota...
            raise VectorStoreError(f"Pinecone call failed: {exc}") from exc

    async def upsert(self, tenant_id: str, records: list[ChunkRecord]) -> None:
        vectors = [{"id": r.id, "values": r.values, "metadata": r.metadata} for r in records]
        for i in range(0, len(vectors), UPSERT_BATCH):
            await self._run(
                self.index.upsert,
                vectors=vectors[i : i + UPSERT_BATCH],
                namespace=tenant_id,  # layer 1
                show_progress=False,
            )

    def _ids_with_prefix(self, tenant_id: str, prefix: str) -> list[str]:
        ids: list[str] = []
        for page in self.index.list(prefix=prefix, namespace=tenant_id):
            ids.extend(v.id for v in page.vectors)
        return ids

    async def delete_document(self, tenant_id: str, doc_id: str) -> int:
        # Serverless indexes list IDs by prefix, so "{doc_id}-" finds every chunk of a doc.
        ids = await self._run(self._ids_with_prefix, tenant_id, f"{doc_id}-")
        for i in range(0, len(ids), 1000):
            await self._run(self.index.delete, ids=ids[i : i + 1000], namespace=tenant_id)
        return len(ids)

    async def query(self, tenant_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        res = await self._run(
            self.index.query,
            vector=vector,
            top_k=top_k,
            namespace=tenant_id,  # layer 1
            filter={"tenant_id": {"$eq": tenant_id}},  # layer 2
            include_metadata=True,
        )
        chunks = [_to_chunk(tenant_id, m.id, m.score, dict(m.metadata or {})) for m in res.matches]
        return [c for c in chunks if c is not None]

    async def get_metadata(self, tenant_id: str, vector_id: str) -> dict | None:
        res = await self._run(self.index.fetch, ids=[vector_id], namespace=tenant_id)
        vec = (res.vectors or {}).get(vector_id)
        return dict(vec.metadata or {}) if vec else None

    async def count(self, tenant_id: str) -> int:
        ids = await self._run(self._ids_with_prefix, tenant_id, "")
        return len(ids)

    async def ping(self) -> str:
        if not await self._run(self._pc.has_index, self._index_name):
            return f"Pinecone reachable; index '{self._index_name}' not created yet (created on first start with an LLM key)"
        await self._run(self.index.describe_index_stats)
        return f"Pinecone index '{self._index_name}' reachable"


# ----------------------------------------------------------------- in-memory ------
def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryStore:
    """namespace -> {vector_id -> (values, metadata)}. Mirrors PineconeStore exactly."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, tuple[list[float], dict]]] = {}

    async def upsert(self, tenant_id: str, records: list[ChunkRecord]) -> None:
        ns = self._data.setdefault(tenant_id, {})
        for r in records:
            ns[r.id] = (r.values, r.metadata)  # same id => overwrite, like Pinecone

    async def delete_document(self, tenant_id: str, doc_id: str) -> int:
        ns = self._data.get(tenant_id, {})
        ids = [vid for vid in ns if vid.startswith(f"{doc_id}-")]
        for vid in ids:
            del ns[vid]
        return len(ids)

    async def query(self, tenant_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        ns = self._data.get(tenant_id, {})  # layer 1: only this tenant's namespace
        scored = [
            (vid, _cosine(vector, values), md)
            for vid, (values, md) in ns.items()
            if md.get("tenant_id") == tenant_id  # layer 2
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        chunks = [_to_chunk(tenant_id, vid, s, md) for vid, s, md in scored[:top_k]]
        return [c for c in chunks if c is not None]

    async def get_metadata(self, tenant_id: str, vector_id: str) -> dict | None:
        hit = self._data.get(tenant_id, {}).get(vector_id)
        return dict(hit[1]) if hit else None

    async def count(self, tenant_id: str) -> int:
        return len(self._data.get(tenant_id, {}))

    async def ping(self) -> str:
        return "in-memory store (data is lost on restart)"
