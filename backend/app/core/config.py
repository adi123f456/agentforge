"""Environment-backed application configuration for AgentForge.

Loads all runtime settings strictly from process environment variables and an
optional `.env` file via `pydantic-settings`. No API keys or secrets are
hardcoded in source code. Use `get_settings()` for cached access or call
`get_settings.cache_clear()` in tests after mutating environment variables.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Canonical runtime configuration loaded from `.env` and environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application runtime
    APP_NAME: str = "AgentForge API"
    APP_VERSION: str = "0.1.0"
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEV_AUTH_BYPASS: bool = False
    DEV_USER_ID: str = "00000000-0000-0000-0000-000000000001"
    DEV_USER_EMAIL: str = "dev@agentforge.local"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    EMBEDDING_DIM: int = Field(default=384, ge=1)

    # Supabase (Auth + Postgres + pgvector)
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    SUPABASE_JWT_SECRET: str = ""

    # LLM providers (free-tier defaults, keys supplied strictly via .env)
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    NIM_API_KEY: str = ""
    NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NIM_MODEL: str = "nvidia/nemotron-3.5-lightning-30b-a3b"

    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com/v1"
    ANTHROPIC_MODEL: str = "claude-3-5-sonnet-latest"

    LLM_TIMEOUT_SECONDS: float = Field(default=45.0, gt=0)

    # Observability (Langfuse)
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    @field_validator("SUPABASE_URL", "GROQ_BASE_URL", "NIM_BASE_URL", "ANTHROPIC_BASE_URL", "LANGFUSE_HOST")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated `CORS_ORIGINS` into a clean list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def is_supabase_configured(self) -> bool:
        """Return True when Supabase URL and an API key are present."""
        return bool(self.SUPABASE_URL and (self.SUPABASE_SERVICE_ROLE_KEY or self.SUPABASE_ANON_KEY))

    @property
    def is_dev_auth_bypass_active(self) -> bool:
        """Auth bypass is permitted ONLY when explicitly enabled in development."""
        return self.APP_ENV == "development" and self.DEV_AUTH_BYPASS


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton `Settings` instance."""
    return Settings()
