"""FastAPI app: the JSON API the UI calls, and the UI itself, from one process."""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import get_settings
from ..tenancy import Tenant, TenantError, TenantRegistry, UnknownTenant, resolve_tenant
from .service import Answer, Comparison, DemoService

STATIC = Path(__file__).parent / "static"


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


def create_app(service: DemoService | None = None) -> FastAPI:
    app = FastAPI(title="Biomedical RAG assistant", version="1.2.0")
    settings = get_settings()
    state = {"service": service}
    # tenant_id -> DemoService. Each one reads only its own collection, so a service
    # built for one tenant has no way to reach another's passages.
    per_tenant: dict[str, DemoService] = {}

    registry: TenantRegistry | None = None
    if settings.multi_tenant:
        # Fail at startup, not on the first request. A deployment that advertises
        # tenant isolation and cannot load its registry must not come up at all.
        registry = TenantRegistry.from_file(settings.tenant_registry)

    def current_tenant(authorization: str | None = Header(default=None)) -> Tenant | None:
        """Resolve the caller, or refuse. Single-tenant deployments resolve to None."""
        if registry is None:
            return None
        try:
            return resolve_tenant(registry, authorization)
        except UnknownTenant as exc:
            raise HTTPException(
                status_code=401,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except TenantError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def svc(tenant: Tenant | None = None) -> DemoService:
        if tenant is None:
            if state["service"] is None:
                state["service"] = DemoService(settings)
            return state["service"]
        if tenant.tenant_id not in per_tenant:
            # The collection comes from the tenant, never from the request. A caller
            # cannot name the collection they want to read.
            scoped = settings.model_copy(update={"chroma_collection": tenant.collection})
            if tenant.answerer:
                scoped = scoped.model_copy(update={"answerer": tenant.answerer})
            per_tenant[tenant.tenant_id] = DemoService(scoped)
        return per_tenant[tenant.tenant_id]

    @app.get("/api/health")
    def health() -> dict:
        """Liveness. Open, so it carries nothing that belongs to a tenant.

        The mode describes which models the deployment is configured with. That is
        useful locally and is withheld once the deployment is multi-tenant, where the
        caller has not identified themselves and the answer would describe somebody
        else's configuration as much as their own.
        """
        body = {"status": "ok", "multi_tenant": registry is not None}
        if registry is None:
            body["mode"] = svc().mode
        return body

    @app.get("/api/overview")
    def overview(tenant: Tenant | None = Depends(current_tenant)) -> dict:
        return svc(tenant).overview()

    def _fail(exc: Exception) -> HTTPException:
        """Turn a failure into JSON the UI can show.

        Without this a missing provider package or a rejected key comes back as a
        plain-text 500, and the browser reports a JSON parse error instead of the
        reason, which is the one thing you need to see.
        """
        if isinstance(exc, ValueError):
            return HTTPException(status_code=422, detail=str(exc))
        if isinstance(exc, RuntimeError):
            return HTTPException(status_code=503, detail=str(exc))
        return HTTPException(
            status_code=502,
            detail=f"The answer provider failed ({type(exc).__name__}): {exc}",
        )

    @app.post("/api/compare", response_model=Comparison)
    def compare(
        request: CompareRequest, tenant: Tenant | None = Depends(current_tenant)
    ) -> Comparison:
        try:
            return svc(tenant).compare(request.question, request.k)
        except Exception as exc:
            raise _fail(exc) from exc

    @app.post("/api/ask", response_model=Answer)
    def ask(request: CompareRequest, tenant: Tenant | None = Depends(current_tenant)) -> Answer:
        try:
            return svc(tenant).ask(request.question, request.k)
        except Exception as exc:
            raise _fail(exc) from exc

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
