# Contributing to AgentForge

Thank you for contributing to AgentForge! Please follow this workflow so builds, tests, and security checks stay green.

## Branch & Pull Request Flow

1. Fork or branch from `main` using a descriptive branch name (e.g., `feat/rag-rerank` or `fix/rate-limit-headers`).
2. Keep changes focused and aligned with the domain package structure (`backend/app/<domain>/` and `frontend/src/pages/`).
3. Run both the backend test suite and frontend production build before opening a PR.
4. Open a pull request targeting `main` and verify that the GitHub Actions CI (`backend` and `frontend` jobs) passes.

## Local Verification Commands

### Backend (`pytest`)

```powershell
# From repo root (Windows PowerShell)
backend\.venv\Scripts\pytest.exe -v
```

```bash
# macOS / Linux
cd backend && .venv/bin/pytest -v
```

### Frontend (`tsc --noEmit && vite build`)

```bash
cd frontend && npm ci && npm run build
```

## Security & Secrets Rules

- **NEVER commit `.env`** or any real API keys, tokens, JWT secrets, or webhook secrets (`GROQ_API_KEY`, `NIM_API_KEY`, `ANTHROPIC_API_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `LANGFUSE_SECRET_KEY`, `AUTOMATION_WEBHOOK_SECRET`, etc.).
- Add new environment variables to `.env.example` with empty or safe placeholder values only.
- Keep `DEV_AUTH_BYPASS=false` in staging/production configs (`render.yaml`, `backend/Dockerfile`, CI).
