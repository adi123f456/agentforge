# AgentForge — Resume Bullets, LinkedIn & Elevator Pitch

Verified project metrics from the codebase (use only what fits your target role):
- **7 domain modules** (`rag`, `react`, `router`, `observability`, `memory`, `evals`, `automations`) + shared `core` & `llm` layers
- **40 API paths / 49 OpenAPI operations** across FastAPI + React/TypeScript (9 routed UI pages)
- **3 LLM tiers/providers** behind one async `LLMClient` (`small` Groq, `mid` NVIDIA NIM, `large` Anthropic Claude) with Pydantic structured-output retries
- **11 PostgreSQL tables** with `pgvector` HNSW cosine indexes, `tsvector` GIN indexes, and `auth.uid()` Row Level Security
- **215+ passing pytest tests** (~90% overall backend coverage, 99%+ on `app.core` and `app.llm`)

---

## 3 ATS-Friendly Resume Bullet Options

### Option 1 — Full-Stack AI Systems Engineer (Balanced)
- **AgentForge — Full-Stack AI Agent Engineering Platform** *(Python, FastAPI, React, TypeScript, Supabase pgvector)*
  - Engineered a 7-domain AI platform (40 REST/SSE endpoints, 11 RLS-isolated Postgres/`pgvector` tables) unifying hybrid RAG, streaming ReAct agents, semantic cost routing, observability, evals, and idempotent workflows.
  - Built a guarded hybrid RAG pipeline combining 384-dim HNSW vector search and BM25/`tsvector` via Reciprocal Rank Fusion (`k=60`), prompt-injection scanning, `<untrusted_document_context>` delimiting, and claim-level grounding checks to eliminate unverified hallucinations.
  - Designed a difficulty-based LLM router (`small` Groq / `mid` NIM / `large` Claude) with circuit-breaker fallbacks and counterfactual baseline savings tracking, alongside restart-safe Human-in-the-Loop (HITL) approval gates and 215+ automated pytest tests (99%+ core coverage).

### Option 2 — Agent Reliability, Safety & Infrastructure Focus
- **AgentForge — Production AI Agent Runtime & Guardrails** *(FastAPI, Pydantic v2, Supabase, Langfuse, Docker)*
  - Architected a bounded async ReAct runtime with SSE streaming, explicit tool allowlisting, AST-only math evaluation (zero `eval()`), canonical-arg loop detection (`A-B-A-B` cycle breaking), and database-persisted HITL pause/resume across server restarts.
  - Implemented defense-in-depth security: fail-closed Supabase JWT auth, Row Level Security across all 11 tables, constant-time HMAC-SHA256 webhook verification with `idempotency_key` deduplication, sliding-window rate limiting, and recursive secret redaction across logs, traces, and Langfuse exports.
  - Shipped an LLM-as-judge evaluation harness (`agentforge_core` & `rag_grounding` suites) with Generate → Critique → Revise refinement and automated regression detection (`>5%` score drop), achieving 215+ passing tests and clean CI builds.

### Option 3 — Concise 3-Bullet Compact Format (1-Page Resume)
- **AgentForge** — Built a full-stack AI agent platform (FastAPI, React/TS, Supabase `pgvector`, 40 API endpoints, 215+ pytest tests) featuring hybrid RRF RAG with prompt-injection defense and mandatory page citations.
- Implemented a streaming ReAct agent with AST-safe tools, loop detection, restart-safe HITL approval state (`approvals` JSONB), and a 3-tier cost router (Groq/NIM/Claude) with circuit-breaker fallbacks and baseline savings analytics.
- Added nested trace waterfalls with recursive secret redaction, optional Langfuse export, sliding-window memory compaction, LLM-as-judge regression evals, multi-agent debate, and idempotent DAG lead automations.

---

## LinkedIn Project Description

**AgentForge — Production-Oriented AI Agent Engineering Platform**

I built **AgentForge**, an end-to-end open-source platform for shipping reliable, observable, and cost-controlled AI agents using **FastAPI, Pydantic v2, Supabase (Auth + Postgres + pgvector), React, TypeScript, and Langfuse**.

**What's inside:**
- **Grounded Hybrid RAG**: PDF/TXT/MD ingestion preserving page numbers, 384-dim `pgvector` HNSW + BM25/`tsvector` search fused with Reciprocal Rank Fusion (`k=60`), prompt-injection guardrails, and claim-level grounding verification with inline citations.
- **Safe ReAct & HITL Approvals**: SSE-streamed Thought-Action-Observation loop with an explicit tool allowlist, pure-AST calculator, `A-B-A-B` loop detection, and restart-safe Human-in-the-Loop pause/edit/resume persisted in Postgres.
- **Semantic Cost Router**: Routes prompts across Groq (`small`), NVIDIA NIM (`mid`), and Anthropic Claude (`large`) with circuit-breaker fallbacks and real-time savings vs. an always-largest-model baseline.
- **Observability, Evals & Automations**: Nested span waterfall tracing with recursive secret redaction, sliding-window + long-term memory isolation, LLM-as-judge regression evals, multi-agent debate, and HMAC-verified idempotent DAG workflows.

Backed by **215+ automated tests** (99%+ core coverage), Row Level Security across 11 Postgres tables, and free-tier Docker/Render/Vercel deployment configs—and runs 100% locally with zero API keys required.

---

## 2-Line Elevator Pitch

> **AgentForge** is a full-stack AI agent engineering platform that replaces fragile prompt scripts with grounded hybrid RAG, streaming ReAct agents with Human-in-the-Loop approvals, and 3-tier LLM cost routing—all backed by Postgres Row Level Security, secret-redacted tracing, automated evals, and 215+ tests. It runs locally with zero API keys and deploys cleanly to free-tier Supabase, Render, and Vercel.
