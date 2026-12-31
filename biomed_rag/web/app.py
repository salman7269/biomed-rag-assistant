"""FastAPI app: the JSON API the UI calls, and the UI itself, from one process."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import get_settings
from .service import Answer, Comparison, DemoService

STATIC = Path(__file__).parent / "static"


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


def create_app(service: DemoService | None = None) -> FastAPI:
    app = FastAPI(title="Biomedical RAG assistant", version="1.1.0")
    state = {"service": service}

    def svc() -> DemoService:
        if state["service"] is None:
            state["service"] = DemoService(get_settings())
        return state["service"]

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "mode": svc().mode}

    @app.get("/api/overview")
    def overview() -> dict:
        return svc().overview()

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
    def compare(request: CompareRequest) -> Comparison:
        try:
            return svc().compare(request.question, request.k)
        except Exception as exc:
            raise _fail(exc) from exc

    @app.post("/api/ask", response_model=Answer)
    def ask(request: CompareRequest) -> Answer:
        try:
            return svc().ask(request.question, request.k)
        except Exception as exc:
            raise _fail(exc) from exc

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
