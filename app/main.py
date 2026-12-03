"""FastAPI app: routes, error handlers, startup.

Run:  uvicorn app.main:app --reload
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Path, Request
from fastapi.responses import JSONResponse

from app.agent.graph import run_agent
from app.config import get_settings
from app.errors import AppError, NothingToIngestError
from app.ingest import ingest_documents
from app.schemas import (
    TENANT_ID_PATTERN,
    AskRequest,
    AskResponse,
    ComponentHealth,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    TenantStats,
)
from app.services import Services, build_services

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

TenantId = Annotated[str, Path(pattern=TENANT_ID_PATTERN, description="Customer id, e.g. 'acme'")]
HEALTH_TIMEOUT = 8.0


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.services is None:
            app.state.services = await asyncio.to_thread(build_services, get_settings())
        yield

    app = FastAPI(title="Brand Q&A Agent", version="1.0.0", lifespan=lifespan)
    app.state.services = services

    def svc(request: Request) -> Services:
        return request.app.state.services

    # ------------------------------------------------------------ errors ----------
    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        body = {"error": exc.code, "detail": exc.detail}
        if isinstance(exc, NothingToIngestError):
            body["failed_documents"] = exc.failures
        return JSONResponse(status_code=exc.status_code, content=body)

    # ------------------------------------------------------------ routes ----------
    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        s = svc(request)

        async def check(coro) -> ComponentHealth:
            try:
                result = await asyncio.wait_for(coro, HEALTH_TIMEOUT)
                return ComponentHealth(ok=True, detail=result)
            except Exception as exc:
                return ComponentHealth(ok=False, detail=f"{type(exc).__name__}: {exc}"[:300])

        async def llm_ping() -> str:
            await s.embeddings.aembed_query("health check")
            return f"OpenAI embeddings reachable ({s.settings.embedding_model})"

        vector_db, llm = await asyncio.gather(check(s.store.ping()), check(llm_ping()))
        return HealthResponse(status="ok" if vector_db.ok and llm.ok else "degraded", vector_db=vector_db, llm=llm)

    @app.post("/tenants/{tenant_id}/ingest", response_model=IngestResponse)
    async def ingest(tenant_id: TenantId, body: IngestRequest, request: Request) -> IngestResponse:
        s = svc(request)
        return await ingest_documents(
            tenant_id, body.documents, store=s.store, embeddings=s.embeddings, settings=s.settings
        )

    @app.post("/tenants/{tenant_id}/ask", response_model=AskResponse)
    async def ask(tenant_id: TenantId, body: AskRequest, request: Request) -> AskResponse:
        return await run_agent(svc(request).graph, tenant_id, body.question)

    @app.get("/tenants/{tenant_id}/stats", response_model=TenantStats)
    async def stats(tenant_id: TenantId, request: Request) -> TenantStats:
        """How many chunks this tenant has stored. Used to show that re-ingesting does not grow it."""
        return TenantStats(tenant_id=tenant_id, vector_count=await svc(request).store.count(tenant_id))

    return app


app = create_app()
