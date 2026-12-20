# AgentForge Architecture Guide

## 1. Platform Overview

AgentForge is a modular AI engineering platform built on **FastAPI**, **Supabase (Auth + PostgreSQL + pgvector)**, and **React + Vite + TypeScript + Tailwind CSS**. Every domain shares a single Pydantic v2 schema contract (`backend/app/core/schemas.py`) mirrored in TypeScript (`frontend/src/types/api.ts`).

The platform supports **dual-mode persistence**:
- **Supabase Mode**: Uses `SupabaseDatabase` over async PostgREST and pgvector RPCs (`match_chunks_hybrid` and `match_memories`) with strict `auth.uid()` Row Level Security (RLS) across all 11 tables.
- **Local In-Memory Mode**: Uses `InMemoryDatabase` when Supabase credentials are unset, preserving user isolation, unique `idempotency_key` checks, cosine vector search, lexical keyword search, and Reciprocal Rank Fusion (RRF).

## 2. Unified LLM Abstraction & Cost Routing

All LLM calls flow through `LLMClient` behind three logical tiers:
- **Small Tier (`small`)**: Groq (`llama-3.1-8b-instant`) for fast classification, simple Q&A, and cheap extraction.
- **Mid Tier (`mid`)**: NVIDIA NIM (`meta/llama-3.1-70b-instruct`) for moderate reasoning, synthesis, and debate judging.
- **Large Tier (`large`)**: Anthropic Claude (`claude-3-5-sonnet-latest`) for complex multi-step architecture and high-stakes tasks.

The semantic router classifies prompts into `simple`, `moderate`, or `complex` buckets, records baseline-vs-actual USD spend, and automatically walks a fallback chain if a provider is unconfigured or returns a retryable error.

Structured outputs use `generate_structured()`, which strips markdown fences, validates JSON against any Pydantic v2 model, and retries up to 3 times with the exact validation error message fed back to the model.

## 3. Hybrid RAG Pipeline & Prompt-Injection Defense

Document ingestion supports PDF (`pypdf` preserving 1-based `page_number`), Markdown (`.md`), and plain text (`.txt`) files up to 10 MB:
1. Filename sanitization strips POSIX and Windows path traversal segments.
2. Sliding-window chunking defaults to **800 characters** with **150 characters** overlap, preferring paragraph and sentence boundaries within each source page.
3. Every chunk is scanned by `app/rag/security.py` for prompt-injection markers (instruction overrides, system-prompt exfiltration, role spoofing). Flagged chunks remain traceable in metadata (`injection_flagged`, `injection_risk_score`).
4. Chunks are embedded into **384-dimensional unit vectors** via an optional OpenAI-compatible `EMBEDDING_API_URL` or deterministic zero-dependency local SHA-256 feature hashing.
5. Retrieval fuses pgvector HNSW cosine similarity and PostgreSQL `tsvector` GIN full-text search via **Reciprocal Rank Fusion (RRF, `k = 60`)**, then reranks candidates and returns inline citations with exact filenames and page numbers.
6. A grounding verifier checks whether answer claims are supported by retrieved excerpts and flags unsupported claims.

## 4. ReAct Agent Loop & Human-in-the-Loop (HITL)

The ReAct engine runs Thought-Action-Observation loops up to `max_steps` (default 6, max 20) with SSE streaming events: `step`, `tool_call`, `token`, `approval_required`, `done`, and `error`.

High-impact tools (`requires_approval=True`) pause execution immediately, serialize `paused_state` into the `approvals` table with status `pending`, and wait for a human reviewer to **approve**, **edit** (`edited_args`), or **reject** the call before resuming.

## 5. Observability, Evals & Debate Arena

- **Observability**: Every request receives a correlation `request_id` and structured JSON logs. Sensitive values (API keys, Bearer tokens, secrets) are scrubbed by `redaction.py`. Traces persist nested `spans` (`router`, `retrieval`, `llm`, `tool`, `guardrail`, `workflow`) to `traces` and optionally export to Langfuse when keys are set.
- **Rate Limiting**: Sliding-window middleware defaults to 120 requests per 60 seconds.
- **Evals & Debate**: Automated datasets (`agentforge_core`, `rag_grounding`) score `correctness`, `groundedness`, `relevance`, and `overall` quality with trend tracking. The Debate Arena runs structured proponent-vs-opponent rounds followed by a judge verdict.

## 6. Automations & Lead Pipeline

Workflow automations support `webhook`, `schedule`, `manual`, and `event` triggers with step types `llm`, `tool`, `webhook_call`, `score_lead`, and `notify`. Every webhook trigger enforces constant-time **HMAC-SHA256** verification on `X-Webhook-Signature` using per-automation secrets or `AUTOMATION_WEBHOOK_SECRET`. Runs enforce a database-level `UNIQUE` constraint on `idempotency_key` to guarantee at-most-once execution.
