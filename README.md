# AgentForge

**A production-oriented, free-tier-first AI agent engineering platform.**

AgentForge brings together grounded hybrid RAG, a streaming ReAct agent with safe tools and Human-in-the-Loop (HITL) approvals, difficulty-based LLM cost routing, end-to-end observability with secret redaction, short- and long-term memory isolation, automated LLM-as-judge evaluations, multi-agent debate, and idempotent DAG automations — all in one typed FastAPI + Supabase + React monorepo.

It runs completely out of the box in **local offline mode** (in-memory database, deterministic 384-dim embeddings, heuristic/extractive fallbacks, zero API keys required) and upgrades seamlessly to **Supabase (Auth + Postgres + pgvector)**, **Groq / NVIDIA NIM / Anthropic Claude**, and **Langfuse** simply by setting environment variables.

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

    LLM --> Small["small: Groq\nllama-3.1-8b-instant"]
    LLM --> Mid["mid: NVIDIA NIM\nmeta/llama-3.1-70b-instruct"]
    LLM --> Large["large: Anthropic Claude\nclaude-3-5-sonnet-latest"]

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
| **Observability** | `/traces` | `/api/observability` | Async `start_trace` / `start_span` context managers capturing nested `parent_id`, latency, tokens, cost, and errors; hierarchical span waterfall UI; recursive secret redaction across logs, traces, and exports; `RequestIDMiddleware` (`X-Request-ID`); sliding-window `RateLimitMiddleware` (`120` req / `60s`, HTTP `429` + `Retry-After`); uniform `ApiError` responses; optional non-blocking Langfuse REST ingestion. |
| **Memory & HITL** | `/approvals` | `/api/memory`, `/api/approvals` | Sliding-window short-term conversation memory with automatic overflow compaction into rolling summaries; long-term semantic memory recall blending cosine similarity (`0.78`), exponential recency decay (`0.14`, 14-day half-life), and importance (`0.08`); `RISK_POLICIES` allowlist failing closed to `high` for unknown tools; one-shot `pending -> approved/rejected/edited` approval transitions persisted in Postgres with `paused_state`. |
| **Evals & Debate** | `/evals`, `/debate` | `/api/evals`, `/api/debate` | Built-in Pydantic-validated datasets (`agentforge_core`, `rag_grounding`); LLM-as-judge (`0.40` correctness, `0.30` groundedness, `0.30` relevance) with deterministic `[lexical_fallback]`; optional Generate → Critique → Revise refiner loop reporting `score_delta`; automated regression detection (`default=0.05`); 1–5 round `proponent` vs `opponent` multi-agent debate with structured judge `DebateVerdict`. |
| **Automations & Leads** | `/automations` | `/api/automations`, `/api/leads` | Declarative `trigger -> agent -> actions` DAG workflow engine supporting `webhook`, `cron`, `email`, and `form` triggers; pure-Python 5-field cron parser/validator; constant-time HMAC-SHA256 `X-Webhook-Signature` verification; unique `idempotency_key` deduplication via `DuplicateRecordError`; exponential retry metadata; built-in **Lead Research & HITL Outreach** pipeline scoring leads (`0–100`, `hot`/`warm`/`cold`) and queuing outreach drafts in `approvals`. |

---

## Tech Stack

- **Backend**: Python 3.11+, FastAPI (`>=0.115`), Pydantic v2 (`>=2.7`), `pydantic-settings`, async `httpx`, `pypdf`, `uvicorn`, `pytest` + `pytest-asyncio`
- **Database & Auth**: Dual-mode `DatabaseBackend` — `InMemoryDatabase` (local dev/tests) or **Supabase** (Auth + PostgreSQL + `pgvector` HNSW cosine index + generated `tsvector` GIN index + Row Level Security via `auth.uid()`)
- **LLM Providers**: Unified async `LLMClient` facade (`backend/app/llm/base.py`) with `generate_structured()` Pydantic validation retry loop (`max_retries=3`):
  - `small` — Groq (`llama-3.1-8b-instant`)
  - `mid` — NVIDIA NIM (`meta/llama-3.1-70b-instruct`)
  - `large` — Anthropic Claude (`claude-3-5-sonnet-latest`)
- **Observability**: Structured JSON logging with `contextvars`, recursive secret redaction, optional Langfuse REST exporter (`/api/public/ingestion`)
- **Frontend**: React 18, Vite 6, TypeScript 5.6, Tailwind CSS 3.4, `react-router-dom` 6, `lucide-react`

---

## Repository Structure

```text
agentforge/
├── backend/
│   ├── app/
│   │   ├── core/            # config, auth, dual-mode database, canonical Pydantic schemas
│   │   ├── llm/             # LLMClient ABC, Groq/NIM/Anthropic providers, generate_structured
│   │   ├── rag/             # embeddings, ingestion, security, retrieval (RRF+rerank), grounding, agent
│   │   ├── react/           # allowlisted tools, AST calculator, LoopDetector, SSE streaming, HITL loop
│   │   ├── router/          # pricing table, difficulty classifier, fallback chains, circuit breaker
│   │   ├── observability/   # redaction, JSON logging, tracer, Langfuse client, middleware
│   │   ├── memory/          # short-term windowing, long-term recall, RISK_POLICIES & HITLManager
│   │   ├── evals/           # datasets, judge, Generate->Critique->Revise refiner, runner, debate
│   │   ├── automations/     # HMAC security, cron parser, DAG workflow engine, lead pipeline
│   │   └── main.py          # FastAPI entry point, CORS, /health, register_routers(app)
│   ├── tests/               # Unit and API test suites across core + all 7 domains
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/      # Domain UI components (rag, chat, cost, traces, approvals, evals, debate, automations)
│       ├── pages/           # HomePage + 8 domain pages matching Layout sidebar routes
│       ├── lib/api.ts       # Typed fetch wrapper + POST streamSSE helper
│       ├── types/api.ts     # TypeScript mirror of backend/app/core/schemas.py
│       └── App.tsx          # Route wiring inside Layout
├── supabase/
│   └── migrations/
│       └── 001_initial_schema.sql  # 11 tables, pgvector HNSW, GIN tsvector, RLS, hybrid RPCs
├── docs/
│   ├── API.md               # Endpoint, SSE, error, and ownership contracts
│   ├── ARCHITECTURE.md      # Deep-dive system design with Mermaid diagrams
│   ├── DEMO.md              # Step-by-step live demo script (UI + curl)
│   └── INTERVIEW_NOTES.md   # 20 senior/staff AI-engineering Q&As
├── .env.example
└── README.md
```

---

## Local Quickstart

No paid API keys or database setup are required to run AgentForge locally.

### 1. Configure environment

```powershell
# From the repository root (agentforge/)
copy .env.example backend\.env
```

Default local settings in `.env.example` keep `APP_ENV=development` and `DEV_AUTH_BYPASS=true` so you can explore the UI and API immediately without configuring Supabase JWTs. Leave provider keys blank to run in deterministic offline mode, or populate any subset of `GROQ_API_KEY`, `NIM_API_KEY`, `ANTHROPIC_API_KEY`, `SUPABASE_*`, and `LANGFUSE_*`.

### 2. Start the backend

```powershell
cd backend
.\.venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```

Verify health:

```powershell
curl http://localhost:8000/health
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 3. Start the frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 4. Run tests & production build

```powershell
# Full backend pytest suite (all 8 test directories)
cd backend
.\.venv\Scripts\pytest -v

# Frontend TypeScript check + Vite production bundle
cd frontend
npm run build
```

> **Optional — Seed demo data**: Run `backend\.venv\Scripts\python scripts/seed.py` (when available in your checkout) to populate sample documents, conversations, memories, approvals, traces, eval runs, automations, and leads into the configured database backend.

---

## Free-Tier Deployment Overview

AgentForge is designed to run on free-tier infrastructure end to end:

| Layer | Recommended Service | Notes |
| --- | --- | --- |
| **Database & Auth** | **Supabase** (Free tier) | Apply `supabase/migrations/001_initial_schema.sql` in the SQL Editor. Enables `pgcrypto`, `vector(384)`, HNSW cosine indexes, `tsv` GIN index, `match_chunks_hybrid` / `match_memories` RPCs, and RLS on all 11 tables. |
| **Backend API** | **Render** (Web Service) or Docker | Set `APP_ENV=production` and `DEV_AUTH_BYPASS=false`. Provide `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_JWT_SECRET`, `CORS_ORIGINS` (your Vercel URL), and LLM keys. Health check path: `/health`. |
| **Frontend SPA** | **Vercel** | Deploy `frontend/` with Vite (`npm run build`, output `dist`). Configure `VITE_API_BASE_URL` pointing to your Render backend URL. |
| **LLM Inference** | **Groq** + **NVIDIA NIM** + **Anthropic** | Free-tier quotas cover `small` (Groq) and `mid` (NIM); `large` (Claude) is optional and gracefully falls back down the chain (`large -> mid -> small`) if unconfigured or rate-limited. |
| **Tracing** | **Langfuse Cloud** (Hobby free tier) | Optional. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST`. When omitted, tracing persists locally in Postgres with zero startup errors. |

---

## Screenshots

Drop your captured screenshots into `docs/assets/` using the filenames below to populate the showcase grid:

| View | Preview |
| --- | --- |
| **Overview Dashboard (`/`)** | `![Home Dashboard](docs/assets/home-dashboard.png)` *(capture placeholder — add PNG to render)* |
| **Hybrid RAG & Citations (`/documents`)** | `![Documents RAG](docs/assets/documents-rag.png)` *(capture placeholder — add PNG to render)* |
| **ReAct Streaming Chat (`/chat`)** | `![ReAct Chat](docs/assets/react-chat.png)` *(capture placeholder — add PNG to render)* |
| **Router & Cost Analytics (`/cost`)** | `![Cost Dashboard](docs/assets/cost-dashboard.png)` *(capture placeholder — add PNG to render)* |
| **Trace Span Waterfall (`/traces`)** | `![Traces Waterfall](docs/assets/traces-waterfall.png)` *(capture placeholder — add PNG to render)* |
| **HITL Approvals & Memory (`/approvals`)** | `![Approvals & Memory](docs/assets/approvals-memory.png)` *(capture placeholder — add PNG to render)* |
| **Evals & Trends (`/evals`)** | `![Evals Dashboard](docs/assets/evals-trends.png)` *(capture placeholder — add PNG to render)* |
| **Multi-Agent Debate (`/debate`)** | `![Debate Arena](docs/assets/debate-arena.png)` *(capture placeholder — add PNG to render)* |
| **Automations & Lead Pipeline (`/automations`)** | `![Automations Pipeline](docs/assets/automations-leads.png)` *(capture placeholder — add PNG to render)* |

---

## Security Notes

- **Zero hardcoded secrets**: All credentials are loaded strictly via `pydantic-settings` from `.env` or environment variables (`backend/app/core/config.py`). Automation API responses redact `webhook_secret` before serialization.
- **Fail-closed authentication**: `get_current_user` (`backend/app/core/auth.py`) requires a valid Supabase Bearer JWT (HS256 signature + `exp` check, or live `/auth/v1/user` introspection) and returns HTTP `401` otherwise. `DEV_AUTH_BYPASS` activates **only** when both `APP_ENV=development` and `DEV_AUTH_BYPASS=true`.
- **Tenant isolation everywhere**: Supabase enforces PostgreSQL Row Level Security (`auth.uid() = user_id`) on all 11 tables; `InMemoryDatabase` mirrors ownership checks on every CRUD and search call; `LongTermMemoryManager` adds defense-in-depth validation on returned items.
- **Defense against prompt injection & unsafe execution**:
  - RAG scans both queries and chunks (`backend/app/rag/security.py`), blocks high-risk query injections (`risk_score >= 0.5`), and wraps retrieved passages in `<untrusted_document_context>` while escaping forged closing tags.
  - ReAct uses an explicit tool allowlist (`DEFAULT_ALLOWED_TOOLS`), an AST-only math evaluator with zero `eval()`/`exec()`, and read-only user-scoped `db_read` stripping sensitive fields (`webhook_secret`, `embedding`, etc.).
  - Unknown tools in `RISK_POLICIES` fail closed to `high` risk requiring human approval.
  - Incoming automation webhooks verify `X-Webhook-Signature` via constant-time `hmac.compare_digest` (`backend/app/automations/security.py`).
- **Observability hygiene**: `backend/app/observability/redaction.py` recursively masks API keys, bearer/basic headers, JWTs, cookies, and provider tokens in structured logs, persisted traces, and Langfuse exports.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Plain-language deep dive across all 8 subsystems with Mermaid diagrams
- [docs/API.md](docs/API.md) — REST endpoints, SSE event envelope, `ApiError` contract, and module ownership
- [docs/DEMO.md](docs/DEMO.md) — Step-by-step live demo walkthrough with exact UI flows, prompts, and `curl` commands
- [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) — 20 senior/staff AI-engineering interview questions grounded in this codebase

## License

MIT License. See repository root for terms if a `LICENSE` file is added; free for portfolio, educational, and self-hosted use.
