"""FastAPI entry point for the AgentForge backend API.

Configures CORS, standardized `ApiError` exception handling, the `/health`
endpoint, and a `register_routers(app)` hook that the Stage 2 Integrator uses
to mount all Stage 1 domain routers cleanly without editing core logic.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.database import get_db
from app.core.schemas import ApiError, HealthResponse
from app.llm.base import ProviderError, get_llm_client


def register_routers(app: FastAPI) -> None:
    """Mount Stage 1 domain routers onto the FastAPI application.

    Stage 0 exposes core routes (`/health`) directly. During Stage 2
    integration, import and call `app.include_router(...)` for each domain
    package (`rag`, `react`, `router`, `observability`, `memory`, `evals`,
    `automations`) inside this function.
    """
    _ = app


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AgentForge unified AI engineering platform API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
            payload = ApiError(
                code=str(exc.detail["code"]),
                message=str(exc.detail["message"]),
                details=exc.detail.get("details") or {},
            )
        else:
            payload = ApiError(code=f"http_{exc.status_code}", message=str(exc.detail))
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(ProviderError)
    async def provider_exception_handler(_: Request, exc: ProviderError) -> JSONResponse:
        status_code = exc.status_code or 502
        payload = ApiError(
            code="provider_error",
            message=str(exc),
            details={"provider": exc.provider, "retryable": exc.retryable},
        )
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        db = get_db()
        llm = get_llm_client()
        return HealthResponse(
            status="ok",
            app=settings.APP_NAME,
            version=settings.APP_VERSION,
            environment=settings.APP_ENV,
            database_backend="supabase" if db.name == "supabase" else "memory",
            configured_providers=llm.configured_status(),
        )

    register_routers(app)
    return app


app = create_app()
