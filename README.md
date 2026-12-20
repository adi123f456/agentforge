# AgentForge

Full-stack, free-tier-first AI agent engineering platform built with FastAPI, Supabase (Auth + Postgres + pgvector), React + Vite + TypeScript + Tailwind CSS, and Langfuse.

## Architecture

- **LLM Abstraction (`backend/app/llm/`)**: Single async client routing across `small` (Groq), `mid` (NVIDIA NIM), and `large` (Anthropic Claude) with structured Pydantic v2 output validation and automatic retry.
- **Database (`backend/app/core/database.py`)**: Dual-mode async persistence supporting Supabase PostgREST/pgvector in production and an async-safe in-memory backend (with cosine similarity and keyword search) for local development and tests.
- **Auth (`backend/app/core/auth.py`)**: Supabase JWT verification via `/auth/v1/user` or HS256 secret; strict 401 enforcement with explicit `APP_ENV=development` + `DEV_AUTH_BYPASS=true` opt-in for local dev.
- **Schema (`supabase/migrations/001_initial_schema.sql`)**: Full Postgres + `pgvector` schema with hybrid full-text/HNSW indexes, triggers, and `auth.uid()` Row Level Security on every table.
- **API & Ownership Contract (`docs/API.md`)**: Authoritative REST, SSE, and module ownership specifications for all Stage 1 domains.

## Stage Status

| Stage | Scope | Status |
|-------|-------|--------|
| Stage 0 | Architecture, schemas, SQL migrations, LLM layer, backend/frontend scaffolds | Complete |
| Stage 1 | RAG, ReAct, Router + Cost, Observability, Memory + HITL, Evals + Debate, Automations + Leads | Ready for parallel build |
| Stage 2 | Router & UI integration, end-to-end verification | Pending |

## Quick Start

### Backend
```powershell
cd backend
.\.venv\Scripts\activate
copy ..\.env.example .env
uvicorn app.main:app --reload
```

Run tests:
```powershell
cd backend
.\.venv\Scripts\pytest
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

Build:
```powershell
cd frontend
npm run build
```

See [docs/API.md](docs/API.md) for endpoint contracts and Stage 1 folder ownership.
