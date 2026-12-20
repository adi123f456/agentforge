"""FastAPI entry point for the AgentForge backend API.

Configures observability middleware (RequestID, JSON logging, rate limiting,
standardized `ApiError` exception handlers), CORS, the public `/health`
endpoint, and `register_routers(app)` mounting all Stage 1 domain routers.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.automations import router as automations_router
from app.core.config import get_settings
from app.core.database import get_db
from app.core.schemas import ApiError, HealthResponse
from app.evals import router as evals_router
from app.llm.base import ProviderError, get_llm_client
from app.memory import router as memory_router
from app.observability import install_observability, router as observability_router
from app.rag import router as rag_router
from app.react import router as react_router
from app.router import router as cost_router


def register_routers(app: FastAPI) -> None:
    """Mount all Stage 1 domain routers onto the FastAPI application."""
    app.include_router(rag_router)
    app.include_router(react_router)
    app.include_router(cost_router)
    app.include_router(observability_router)
    app.include_router(memory_router)
    app.include_router(evals_router)
    app.include_router(automations_router)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AgentForge unified AI engineering platform API.",
    )

    install_observability(app)

    # Added after install_observability so CORS wraps rate-limit and error
    # responses (Starlette executes middleware LIFO).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
            "Retry-After",
            "X-Idempotency-Replayed",
        ],
    )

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
