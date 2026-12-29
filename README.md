# AgentForge

**A production-oriented, free-tier-first AI agent engineering platform uniting hybrid RAG, streaming ReAct agents, semantic cost routing, Human-in-the-Loop approvals, observability, automated evals, multi-agent debate, and idempotent workflows in one typed FastAPI + Supabase + React monorepo.**

[Live Demo — Deploy via Vercel + Render](#) · [Architecture](docs/ARCHITECTURE.md) · [API Contract](docs/API.md) · [Live Demo Guide](docs/DEMO.md) · [2–3 Min Video Script](docs/DEMO_SCRIPT.md)

AgentForge runs out of the box in **local offline mode** (in-memory database, deterministic 384-dim embeddings, heuristic/extractive fallbacks, zero API keys required) and upgrades seamlessly to **Supabase (Auth + Postgres + pgvector)**, **Groq / NVIDIA NIM / Anthropic Claude**, and **Langfuse** via environment variables.

---

## System Architecture

```mermaid
flowchart TB
    User["User / Browser"] --> FE["React + Vite + TypeScript\n(Tailwind CSS Dark UI)"]
    FE -->|"REST + SSE\nAuthorization: Bearer JWT"| MW["FastAPI Observability Middleware\n(RequestID + RateLimit + ApiError)"]
    MW --> Auth["Supabase JWT Auth\n(HS256 or /auth/v1/user)"]

    Auth --> RAG["RAG Pipeline\n/api/rag"]
    Auth --> ReAct["ReAct Agent & Tools\n/api/agents"]
    Auth --> Router["Semantic Cost Router\n/api/router"]
    Auth --> Obs["Observability & Traces\n/api/observability"]
    Auth --> Mem["Memory & HITL\n/api/memory, /api/approvals"]
    Auth --> Eval["Evals & Debate\n/api/evals, /api/debate"]
    Auth --> Auto["Automations & Leads\n/api/automations, /api/leads"]

    RAG --> LLM["Unified LLMClient\n(structured output + retry)"]
    ReAct --> LLM
    Router --> LLM
    Mem --> LLM
    Eval --> LLM
    Auto --> LLM

    LLM --> Small["small: Groq\n(openai/gpt-oss-20b / llama-3.1-8b-instant)"]
    LLM --> Mid["mid: NVIDIA NIM\n(nvidia/nemotron-3.5-lightning-30b-a3b)"]
    LLM --> Large["large: Anthropic Claude\n(claude-3-5-sonnet-latest)"]

    RAG --> DB[("DatabaseBackend\nInMemory OR Supabase Postgres + pgvector\n(RLS + HNSW + GIN tsvector)")]
    ReAct --> DB
    Router --> DB
    Obs --> DB
    Mem --> DB
    Eval --> DB
    Auto --> DB

    Obs -.->|"Optional async REST\n(redacted batches)"| LF["Langfuse Cloud / Self-hosted"]
    Auto -.->|"HMAC-SHA256 verified"| WH["External Webhooks"]
```

---

## Feature Matrix

| Domain | UI Route | API Prefix | Key Capabilities |
| --- | --- | --- | --- |
| **Hybrid RAG** | `/documents` | `/api/rag` | PDF (`pypdf` 1-based page numbers), TXT, and MD ingestion; sliding-window chunking (`800` chars, `150` overlap); 384-dim embeddings (local signed feature-hash or remote OpenAI-compatible hook); hybrid vector + BM25 retrieval fused via RRF (`k=60`) and reranked; prompt-injection guard & `<untrusted_document_context>` delimiting; claim-level grounding verification; mandatory citations or exact `"Not found in the uploaded documents."` abstention. |
| **ReAct Agent & Tools** | `/chat` | `/api/agents` | Async Thought-Action-Observation loop with live SSE streaming (`step`, `tool_call`, `token`, `approval_required`, `done`, `error`); explicit allowlist (`web_search`, safe AST `calculator`, user-scoped read-only `db_read`, standalone hybrid `rag_search`, HITL `send_email_draft`); `max_steps` cap; `LoopDetector` catching identical repeats and `A-B-A-B` oscillations; restart-safe HITL pause/resume. |
| **Cost Router** | `/cost` | `/api/router` | Deterministic prompt difficulty classifier (`simple` / `moderate` / `complex`) with optional LLM tie-breaker on borderline bands; routes to `small` (Groq), `mid` (NVIDIA NIM), or `large` (Anthropic Claude); `preferred_tier` override; ordered fallback chains; thread-safe `ProviderHealthTracker` circuit breaker (`failure_threshold=3`, `cooldown_seconds=60.0`); spend vs always-largest-model baseline & savings analytics. |
| **Observability** | `/traces` | `/api/observability` | Async `start_trace` / `start_span` context managers capturing nested `parent_id`, latency, tokens, cost, and errors; hierarchical span waterfall UI; recursive secret redaction across logs, traces, and exports; `RequestIDMiddleware` (`X-Request-ID`); sliding-window `RateLimitMiddleware` (`120` req / `60s`, HTTP `429` + `Retry-After` + `X-RateLimit-*` headers); uniform `ApiError` responses; optional non-blocking Langfuse REST ingestion. |
| **Memory & HITL** | `/approvals` | `/api/memory`, `/api/approvals` | Sliding-window short-term conversation memory with automatic overflow compaction into rolling summaries; long-term semantic memory recall blending cosine similarity (`0.78`), exponential recency decay (`0.14`, 14-day half-life), and importance (`0.08`); `RISK_POLICIES` allowlist failing closed to `high` for unknown tools; one-shot `pending -> approved/rejected/edited` approval transitions persisted in Postgres with `paused_state`. |
| **Evals & Debate** | `/evals`, `/debate` | `/api/evals`, `/api/debate` | Built-in Pydantic-validated datasets (`agentforge_core`, `rag_grounding`); LLM-as-judge (`0.40` correctness, `0.30` groundedness, `0.30` relevance) with deterministic `[lexical_fallback]`; optional Generate → Critique → Revise refiner loop reporting `score_delta`; automated regression detection (`default=0.05`); 1–5 round `proponent` vs `opponent` multi-agent debate with structured judge `DebateVerdict`. |
| **Automations & Leads** | `/automations` | `/api/automations`, `/api/leads` | Declarative `trigger -> agent -> actions` DAG workflow engine supporting `webhook`, `cron`, `email`, and `form` triggers; pure-Python 5-field cron parser/validator; constant-time HMAC-SHA256 `X-Webhook-Signature` verification; unique `idempotency_key` deduplication via `DuplicateRecordError`; exponential retry metadata; built-in **Lead Research & HITL Outreach** pipeline scoring leads (`0–100`, `hot`/`warm`/`cold`) and queuing outreach drafts in `approvals`. |

---

## Tech Stack

- **Backend**: Python 3.11+, FastAPI (`>=0.115`), Pydantic v2 (`>=2.7`), `pydantic-settings`, async `httpx`, `pypdf`, `uvicorn`, `pytest` + `pytest-asyncio`
- **Database & Auth**: Dual-mode `DatabaseBackend` — `InMemoryDatabase` (local dev/tests) or **Supabase** (Auth + PostgreSQL + `pgvector` HNSW cosine index + generated `tsvector` GIN index + Row Level Security across 11 tables via `auth.uid()`)
- **LLM Providers**: Unified async `LLMClient` facade (`backend/app/llm/base.py`) with `generate_structured()` Pydantic validation retry loop (`max_retries=3`), plus retryable 429/502/503/504/timeout handling (`backend/app/llm/providers.py`):
  - `small` — Groq (`openai/gpt-oss-20b` in `.env.example`, `llama-3.1-8b-instant` default in `config.py`)
  - `mid` — NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b` in `.env.example`, `meta/llama-3.1-70b-instruct` default in `config.py`)
  - `large` — Anthropic Claude (`claude-3-5-sonnet-latest`)
- **Observability**: Structured JSON logging with `contextvars`, recursive secret redaction, optional Langfuse REST exporter (`/api/public/ingestion`)
- **Frontend**: React 18, Vite 6, TypeScript 5.6, Tailwind CSS 3.4, `react-router-dom` 6, `lucide-react`, responsive mobile drawer, route-level `ErrorBoundary`, and friendly `StatusBanner` for 429/cold-start/401 errors

---

## Quick Start

### Option A: Docker Compose (Recommended)

```powershell
# From agentforge/
copy .env.example .env
docker compose up --build
```

- Frontend (Nginx SPA + `/api` proxy): `http://localhost:5173`
- Backend API & OpenAPI docs: `http://localhost:8000` · `http://localhost:8000/docs`
- Optional demo data seed: `docker compose --profile seed run --rm seed`

### Option B: Local Development (No Docker, Zero API Keys Required)

1. **Configure environment**:
   ```powershell
   copy .env.example backend\.env
   ```
   `.env.example` sets `APP_ENV=development` and `DEV_AUTH_BYPASS=true` so you can test every page immediately without Supabase JWTs.

2. **Start the backend**:
   ```powershell
   cd backend
   .\.venv\Scripts\activate
   uvicorn app.main:app --reload --port 8000
   ```

3. **Start the frontend** (second terminal):
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:5173`.

4. **Seed demo data (optional)** & **run tests/build**:
   ```powershell
   # Seed 3 sample docs, conversations, memories, approvals, traces, evals, and leads
   backend\.venv\Scripts\python scripts/seed.py

   # Full backend test suite
   cd backend
   .\.venv\Scripts\pytest -v

   # Frontend TypeScript check + production bundle
   cd frontend
   npm run build
   ```

---

## Environment Variables

Every variable defined in `.env.example`:

| Variable | Default / Example | Required | Description |
| --- | --- | --- | --- |
| `APP_NAME` | `AgentForge API` | No | FastAPI service title |
| `APP_VERSION` | `0.1.0` | No | API version reported in `/health` |
| `APP_ENV` | `development` | Yes | `development`, `staging`, `production`, or `test` |
| `DEV_AUTH_BYPASS` | `true` (dev) / `false` (prod) | No | Enables local unauthenticated user **only** when `APP_ENV=development` |
| `DEV_USER_ID` | `00000000-0000-0000-0000-000000000001` | No | UUID used when `DEV_AUTH_BYPASS=true` |
| `DEV_USER_EMAIL` | `dev@agentforge.local` | No | Email used when `DEV_AUTH_BYPASS=true` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Yes | Comma-separated allowed browser origins |
| `PORT` | `8000` | No | Uvicorn listening port in Docker / Render |
| `LOG_LEVEL` | `INFO` | No | Structured JSON log level |
| `EMBEDDING_DIM` | `384` | No | Vector dimension matching `pgvector` `vector(384)` schema |
| `EMBEDDING_API_URL` | `""` | No | Optional OpenAI-compatible `/v1/embeddings` URL (blank = local 384-dim hash) |
| `EMBEDDING_API_KEY` | `""` | No | Bearer key for `EMBEDDING_API_URL` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | No | Remote embedding model name |
| `SUPABASE_URL` | `""` | Prod | Supabase project URL (blank = `InMemoryDatabase`) |
| `SUPABASE_ANON_KEY` | `""` | Prod | Supabase anon/public key |
| `SUPABASE_SERVICE_ROLE_KEY` | `""` | Prod | Supabase service role key (server-side only) |
| `SUPABASE_JWT_SECRET` | `""` | Optional | Enables local HS256 JWT validation without hitting `/auth/v1/user` |
| `GROQ_API_KEY` | `""` | Optional | Groq API key for `small` tier |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | No | Groq OpenAI-compatible base URL |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | No | Groq model ID (`llama-3.1-8b-instant` fallback in `config.py`) |
| `NIM_API_KEY` | `""` | Optional | NVIDIA NIM API key for `mid` tier |
| `NIM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | No | NVIDIA NIM base URL |
| `NIM_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | No | NVIDIA NIM model ID (`meta/llama-3.1-70b-instruct` fallback in `config.py`) |
| `ANTHROPIC_API_KEY` | `""` | Optional | Anthropic API key for `large` tier |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com/v1` | No | Anthropic REST base URL |
| `ANTHROPIC_MODEL` | `claude-3-5-sonnet-latest` | No | Anthropic model ID |
| `LLM_TIMEOUT_SECONDS` | `45` | No | Upstream LLM request timeout in seconds |
| `LANGFUSE_PUBLIC_KEY` | `""` | Optional | Langfuse public key (blank = clean no-op) |
| `LANGFUSE_SECRET_KEY` | `""` | Optional | Langfuse secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | No | Langfuse ingestion host |
| `ENABLE_RATE_LIMIT` | `true` | No | Toggle sliding-window rate limiter |
| `RATE_LIMIT_REQUESTS` | `120` | No | Max requests per window (`RateLimitMiddleware` default) |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | No | Sliding window duration in seconds |
| `AUTOMATION_WEBHOOK_SECRET` | `""` | Optional | Default HMAC-SHA256 secret for `X-Webhook-Signature` |
| `VITE_API_BASE_URL` | `""` | Vercel | Backend base URL for Vite build (blank = relative `/api` proxy) |

---

## Free-Tier Deployment Overview

- **Supabase (Database & Auth)**: Run `supabase/migrations/001_initial_schema.sql` in the SQL Editor to create all 11 RLS-protected tables, `pgvector` HNSW indexes, `tsvector` GIN indexes, and hybrid RPCs.
- **Render (Backend API)**: Blueprint in `render.yaml` (`plan: free`, `runtime: docker`, `rootDir: backend`, `healthCheckPath: /health`). Set `APP_ENV=production`, `DEV_AUTH_BYPASS=false`, `CORS_ORIGINS=<your-vercel-url>`, and your Supabase/LLM keys.
- **Vercel (Frontend SPA)**: Monorepo config in `vercel.json` building `frontend/` to `frontend/dist`. Set `VITE_API_BASE_URL=<your-render-url>`.

---

## Screenshots

Save UI captures under `docs/screenshots/` to render the full gallery:

| View | Capture |
| --- | --- |
| **Overview Dashboard (`/`)** | ![Home Dashboard](docs/screenshots/home.png) |
| **Hybrid RAG & Citations (`/documents`)** | ![Documents RAG](docs/screenshots/documents.png) |
| **ReAct Streaming Chat (`/chat`)** | ![ReAct Chat](docs/screenshots/chat.png) |
| **Router & Cost Analytics (`/cost`)** | ![Cost Dashboard](docs/screenshots/cost.png) |
| **Trace Span Waterfall (`/traces`)** | ![Traces Waterfall](docs/screenshots/traces.png) |
| **HITL Approvals & Memory (`/approvals`)** | ![Approvals & Memory](docs/screenshots/approvals.png) |
| **Evals & Trends (`/evals`)** | ![Evals Dashboard](docs/screenshots/evals.png) |
| **Multi-Agent Debate (`/debate`)** | ![Debate Arena](docs/screenshots/debate.png) |
| **Automations & Lead Pipeline (`/automations`)** | ![Automations Pipeline](docs/screenshots/automations.png) |

---

## Security & Documentation

- **Fail-closed auth & RLS**: `get_current_user` returns HTTP `401` unless a valid Supabase Bearer JWT is presented (or `APP_ENV=development` + `DEV_AUTH_BYPASS=true`). All 11 Postgres tables enforce `auth.uid() = user_id` RLS, mirrored by `InMemoryDatabase`.
- **Prompt injection & tool safety**: RAG scans queries/chunks (`backend/app/rag/security.py`) and wraps chunks in `<untrusted_document_context>`. ReAct enforces `DEFAULT_ALLOWED_TOOLS`, AST-only `calculator` (zero `eval()`), read-only `db_read`, and fail-closed `RISK_POLICIES`.
- **Secret redaction & webhooks**: `backend/app/observability/redaction.py` scrubs API keys/JWTs/cookies from logs, traces, and Langfuse exports. Webhooks require constant-time HMAC-SHA256 verification.

Read more:
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Deep dive & 8 Mermaid subsystem diagrams
- [docs/API.md](docs/API.md) — Complete REST, SSE, and `ApiError` contracts
- [docs/DEMO.md](docs/DEMO.md) — Step-by-step live UI + `curl` walkthrough
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — 2–3 minute narrated video demo script
- [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) — 30 senior/staff AI engineering Q&As
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — Known limitations & production roadmap
- [docs/RESUME.md](docs/RESUME.md) — ATS resume bullets, LinkedIn summary, and elevator pitch

## License

MIT License — see `LICENSE` for details.
