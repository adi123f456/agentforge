# AgentForge — Senior & Staff AI Engineering Interview Notes

Thirty realistic system-design, reliability, security, and evaluation interview questions with concrete answers grounded in AgentForge's actual implementation, trade-offs, and file paths—plus a 2-minute architecture walkthrough and a "What would you improve next?" playbook.

---

## Walk Me Through Your Architecture in 2 Minutes

> "AgentForge is a modular FastAPI + React + Supabase platform structured around a strict Stage 0 contract (`backend/app/core/schemas.py` mirrored in `frontend/src/types/api.ts`) and 7 independent domain packages.
>
> Every request enters through our observability middleware (`backend/app/observability/middleware.py`), which attaches an `X-Request-ID`, enforces a sliding-window rate limit, and converts errors into redacted `ApiError` JSON. Authentication (`app/core/auth.py`) is fail-closed via Supabase Bearer JWTs, with an explicit dev-only bypass when `APP_ENV=development` and `DEV_AUTH_BYPASS=true`.
>
> Behind auth, all LLM calls go through one async `LLMClient` (`app/llm/base.py`) supporting `small` (Groq), `mid` (NVIDIA NIM), and `large` (Anthropic Claude), plus `generate_structured()` (`app/llm/structured.py`) which enforces Pydantic v2 schemas with up to 3 error-feedback retries.
>
> Persistence uses a dual-mode `DatabaseBackend` (`app/core/database.py`): an in-memory store for zero-key local dev and tests, or Supabase Postgres with `pgvector` HNSW indexes, `tsvector` GIN indexes, and `auth.uid()` Row Level Security across all 11 tables.
>
> On top of that foundation sit the 7 domains: (1) **Hybrid RAG** with RRF (`k=60`), prompt-injection scanning, `<untrusted_document_context>` delimiting, and claim-level grounding; (2) **Streaming ReAct** with an explicit tool allowlist, AST-only calculator, and `A-B-A-B` loop detection; (3) **HITL Approvals** persisting `paused_state` JSONB in Postgres so runs survive restarts; (4) **Cost Router** classifying prompt difficulty and tracking savings against an always-Claude baseline with 3-failure circuit breakers; (5) **Observability** with nested span waterfalls, recursive secret redaction, and optional Langfuse export; (6) **Memory** combining sliding-window compaction with recency/importance-weighted semantic recall; and (7) **Evals, Debate & Automations**, featuring LLM-as-judge regression checks, proponent/opponent/judge debates, and HMAC-verified, `idempotency_key`-deduplicated lead workflows."

---

## What Would You Improve Next?

1. **Move in-memory state to Redis for multi-replica horizontal scaling**: Today, `RateLimitMiddleware` buckets, `ProviderHealthTracker` circuit breakers, and `_AUTOMATION_OWNERS` live in single-process memory. Backing them with Redis lets multiple FastAPI/uvicorn workers share limits and circuit state.
2. **Enable dense neural embeddings in production**: The default 384-dim signed feature-hash embedder (`backend/app/rag/embeddings.py`) is zero-dependency and fast, but weak on synonyms and cross-lingual queries. Wiring `EMBEDDING_API_URL` to a hosted 384-dim embedding model upgrades semantic recall without changing the Postgres schema.
3. **Offload long-running tasks to a durable worker queue**: Ingestion of large PDFs, multi-case eval runs, and cron-triggered DAG workflows currently run inside request/in-process async flows. Moving them to Temporal, Celery, or Redis Streams adds durable retries, backpressure, and true cron scheduling.
4. **Upgrade SSE streaming to token-by-token upstream streaming**: `/api/agents/stream` currently streams step/tool/final-token events cleanly, but waits for each provider's `LLMClient.generate()` completion rather than piping raw provider SSE chunks.
5. **Expand adversarial red-team & live Postgres CI**: Add automated prompt-injection fuzzing to `evals/datasets/` and run `001_initial_schema.sql` RLS/RPC integration tests against a real ephemeral Postgres/pgvector container in CI.

---

## 1. Why combine vector search and BM25/tsvector with RRF instead of using vector-only RAG?

- **Answer**: Dense embeddings excel at paraphrases and semantic similarity, but often miss exact identifiers, acronyms, error codes, SKU numbers, and dollar figures (e.g., `claude-3-5-sonnet-latest`, `429`, `vector(384)`). Lexical search nails exact tokens. Fusing both with Reciprocal Rank Fusion (`1 / (60 + rank)`) avoids fragile score-scale normalization because RRF operates strictly on **ranks**, not raw cosine vs BM25 magnitudes.
- **In AgentForge**: `backend/app/rag/retrieval.py` runs `search_vectors` + `search_keywords` (BM25-rescored with `k1=1.5, b=0.75`), fuses via `reciprocal_rank_fusion(..., rrf_k=60)` (or the `match_chunks_hybrid` SQL RPC in `supabase/migrations/001_initial_schema.sql`), then reranks with `0.40 * lexical_signal + 0.35 * vector_score + 0.25 * norm_rrf`.
- **Trade-off**: Extra query latency (~2 index lookups + rerank) vs noticeably higher recall on mixed technical queries.

## 2. Why default to deterministic 384-dim feature-hash embeddings instead of bundling `sentence-transformers`/PyTorch?

- **Answer**: On free-tier hosting (512 MB RAM containers, fast CI), shipping PyTorch + Hugging Face weights bloats images by 1–2 GB and causes cold-start OOMs. A normalized signed feature-hashing embedder over word unigrams, bigrams, and character n-grams gives zero heavy dependencies, exact `vector(384)` parity with `pgvector` HNSW indexes, deterministic tests, and instant offline startup—while keeping a clean remote endpoint hook for production semantic quality.
- **In AgentForge**: `backend/app/rag/embeddings.py` exposes `local_hash_embedding` plus an OpenAI-compatible remote hook via `EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, and `EMBEDDING_MODEL`.
- **Trade-off**: Hash embeddings capture lexical/subword similarity well, not deep cross-lingual semantics or synonyms—so for production semantic recall you enable `EMBEDDING_API_URL` without changing the DB schema.

## 3. How do you defend a RAG pipeline against indirect prompt injection hidden inside uploaded PDFs?

- **Answer**: Treat every retrieved document chunk as **untrusted data** with defense in depth: scan at ingestion, scan incoming queries, escape delimiter tokens inside chunk text, wrap passages in explicit XML boundaries, instruct the system prompt to ignore embedded directives, and verify grounding afterward so injected outputs fail checks.
- **In AgentForge**: `backend/app/rag/security.py` flags `instruction_override`, `role_hijack`, `system_exfiltration`, and `delimiter_breakout`. Queries with `risk_score >= 0.5` are blocked before retrieval (`provider="guardrail"`). `sanitize_untrusted_text()` HTML-escapes forged closing tags (`</untrusted_document_context>`, `<|im_end|>`, `[INST]`), `delimit_untrusted_context()` wraps chunks in `<untrusted_document_context>`, and `agent.py` skips flagged sentences during offline synthesis and records warnings in `grounding.rationale`.
- **Trade-off**: Regex/heuristic guards have low latency and zero false negatives on known patterns, but sophisticated paraphrased injections still require strict delimiter hygiene, least-privilege tools, and HITL gates.

## 4. How do you make a RAG system reliably say "I don't know" instead of hallucinating?

- **Answer**: Enforce **two** independent gates: a pre-generation **relevance gate** (don't even ask the LLM if retrieved evidence is weak) and a post-generation **grounding verifier** (check every factual claim and numeric literal against the source chunks). Both gates fail to a canonical abstention string.
- **In AgentForge**: `backend/app/rag/agent.py` gates on `MIN_RERANK_SCORE = 0.22` and (`MIN_TERM_COVERAGE = 0.25` or `MIN_VECTOR_SCORE = 0.30`). After synthesis, `backend/app/rag/grounding.py` runs `verify_grounding()` via `generate_structured(..., GroundingResult)` or falls back to `verify_grounding_deterministic()`, which enforces `>= 0.55` token overlap **and** requires every numeric literal in a claim to exist in the chunks. Failures return `"Not found in the uploaded documents."`.
- **Trade-off**: Slightly higher false-abstention rate on paraphrased answers when running offline, in exchange for near-zero fabricated numbers.

## 5. How do you keep structured LLM outputs reliable in production without crashing on bad JSON?

- **Answer**: Schema-first generation with bounded error-feedback retries. Always pass the Pydantic JSON Schema in the system prompt, tolerate markdown code fences or surrounding prose when extracting JSON, validate strictly with `model_validate_json()`, and feed the exact `ValidationError` back to the model so it can self-correct.
- **In AgentForge**: `backend/app/llm/structured.py` (`generate_structured`) strips fences safely via `strip_code_fences()`, retries up to `max_retries=3` (4 total attempts), and raises a typed `StructuredOutputError` carrying `attempts`, `last_output`, and `last_error` so callers can degrade gracefully to deterministic fallbacks.
- **Trade-off**: Up to 4x worst-case token spend on misbehaving small models, mitigated by `temperature=0.0` and concise schemas.

## 6. How do you prevent runaway infinite loops in a ReAct agent?

- **Answer**: Combine a hard step budget with canonical call-signature cycle detection. LLMs frequently retry the exact same tool call with slightly reordered JSON keys, or bounce endlessly between two tools (`A → B → A → B`). Canonicalizing arguments (sorted keys) catches both.
- **In AgentForge**: `backend/app/react/loop.py` enforces `AgentRunRequest.max_steps` (default `6`, max `20`) and runs `LoopDetector.check_and_record()` using `canonical_call_signature(tool_name, arguments)`. On an exact repeat or `A-B-A-B` oscillation, the loop halts tool execution immediately and synthesizes a final answer from gathered observations.
- **Trade-off**: Occasionally stops a legitimate retry after a transient failure if the tool returned an identical signature—handled cleanly by distinguishing transient timeouts inside the tool wrapper itself.

## 7. Why never use Python `eval()` for an agent calculator tool, and what else can go wrong with AST math?

- **Answer**: `eval()` enables arbitrary code execution (`__import__('os').system(...)`). Even an AST-only evaluator can be DoS'd with deeply nested ASTs, massive strings, or exponent bombs like `9**9**9`. You must explicitly allowlist AST node types, operators, and functions, reject booleans (since `isinstance(True, int)` in Python!), and cap expression length, node count, exponent magnitude, and result magnitude.
- **In AgentForge**: `backend/app/react/tools.py` implements `_eval_ast_node()` with `_MAX_EXPR_LENGTH = 500`, `_MAX_AST_NODES = 100`, `_MAX_EXPONENT = 1000`, `_MAX_MAGNITUDE = 1e150`, rejecting `ast.Attribute`, imports, comprehensions, and `bool` literals while allowing safe `math` functions and constants (`pi`, `e`, `tau`).

## 8. How do you design Human-in-the-Loop (HITL) pause/resume so it survives server restarts and prevents double-approval races?

- **Answer**: Never hold paused agent execution inside an in-memory coroutine or `asyncio.Event`. Serialize the entire execution snapshot (`paused_state`: prompt, steps, loop detector history, pending tool + args) to the database in `pending` state, return immediately, and make resumption a fresh stateless call that rehydrates from Postgres. Enforce one-shot transitions (`pending -> approved | rejected | edited`).
- **In AgentForge**: `backend/app/react/loop.py` writes `paused_state` into `approvals`; `backend/app/memory/hitl.py` (`HITLManager.process_action`) rejects non-pending transitions with HTTP `409`; `POST /api/agents/resume/{approval_id}` reloads purely from DB state via `load_resumable_state()`, honoring `edited_args` when status is `edited`.
- **Trade-off**: Higher schema discipline (all loop state must be JSON-serializable), but full horizontal scalability and crash safety.

## 9. How should unknown or newly added agent tools be treated by a HITL risk policy?

- **Answer**: **Fail closed.** An allowlist should enumerate known low-risk read-only tools; any unrecognized tool must default to high risk requiring human approval. Additionally, inspect arguments for destructive indicators (like `drop ` or `truncate `) to escalate risk dynamically.
- **In AgentForge**: `RISK_POLICIES` in `backend/app/memory/hitl.py` marks only `calculator`, `rag_search`, `db_read`, and `web_search` as `low` / auto-approved. Unknown tools default to `risk_level="high", requires_approval=True`, and destructive argument keywords escalate to `critical`.

## 10. How do you design a multi-tier LLM cost router and prove it actually saves money?

- **Answer**: Score prompt complexity quickly with deterministic heuristics (so routing adds <1 ms and $0 overhead on clear cases), use a cheap small-model tie-breaker only inside narrow ambiguous boundary bands, and log every request's **actual** cost alongside a counterfactual **always-largest-model baseline** computed on the exact same token counts.
- **In AgentForge**: `backend/app/router/classifier.py` scores prompts on `[0.0, 1.0]` (`<0.30` → `small` Groq, `0.30–0.62` → `mid` NIM, `>=0.62` → `large` Claude; tie-breaker only on `0.24–0.37` and `0.55–0.69`). `pricing.py` calculates exact cost vs `claude-3-5-sonnet-latest` (`$3.00 / $15.00` per 1M tokens) and clamps `savings_usd >= 0.0`.
- **Trade-off**: Heuristic routing can slightly misclassify subtle hard prompts that use short plain language—hence `preferred_tier` override and the optional tie-breaker.

## 11. How do fallback chains and circuit breakers work together during an LLM provider outage?

- **Answer**: Without a circuit breaker, every request pays the full upstream timeout (e.g., 45s) against a dead provider before falling back, wrecking p95 latency and saturating workers. A per-provider circuit breaker opens after `N` consecutive failures so subsequent requests skip straight to the next healthy tier, then half-open probes after a cooldown to recover automatically.
- **In AgentForge**: `backend/app/router/service.py` defines `FALLBACK_CHAINS` (`large → mid → small`, `mid → small → large`, `small → mid → large`) and `ProviderHealthTracker(failure_threshold=3, cooldown_seconds=60.0)` with rolling latency tracking (`max=50` samples). Providers also classify only `{408, 429, 500, 502, 503, 504}` as retryable (`backend/app/llm/providers.py`).
- **Limitation to mention**: Circuit state is currently in-process (per worker); multi-replica deployments should back it with Redis or shared telemetry.

## 12. How do you guarantee strict multi-tenant data isolation in an AI app (not just auth)?

- **Answer**: Use defense in depth across **three** layers: (1) fail-closed JWT authentication, (2) database-enforced Row Level Security (`auth.uid() = user_id`), and (3) application-layer scoping on every query, vector RPC, tool call, and returned object—even for internal tools like `db_read` and `rag_search`.
- **In AgentForge**: `app/core/auth.py` validates HS256 JWTs or `/auth/v1/user` (bypass impossible outside `APP_ENV=development` + `DEV_AUTH_BYPASS=true`). `supabase/migrations/001_initial_schema.sql` enables RLS on all 11 tables. `InMemoryDatabase._is_owned()` mirrors RLS locally. `db_read` blocks the `users` table and strips sensitive columns (`webhook_secret`, `embedding`, tokens), and `LongTermMemoryManager` double-checks `user_id` on returned items.

## 13. Why build a custom dual-mode `DatabaseBackend` (`SupabaseDatabase` + `InMemoryDatabase`) instead of mocking SQL in every test?

- **Answer**: Mocking SQL statements produces brittle tests that pass while real behavior breaks (e.g., forgetting `user_id` filters, missing `UNIQUE` constraints on `idempotency_key`, or breaking cosine math). A real behavioral `InMemoryDatabase` implementing the exact same async ABC lets the entire platform and test suite run deterministically without network access, while `SupabaseDatabase` executes the real PostgREST + pgvector RPCs in production.
- **In AgentForge**: `backend/app/core/database.py` guarantees `DuplicateRecordError`, RLS-style ownership filtering, cosine similarity, and keyword search work identically in both modes.
- **Trade-off**: You must keep `SupabaseDatabase` SQL migrations and `InMemoryDatabase` semantics in sync (e.g., testing migrations against real Postgres in staging/CI before release).

## 14. How do you keep LLM observability useful without leaking secrets or PII into logs and Langfuse?

- **Answer**: Centralize recursive redaction at the boundary **before** data reaches stdout loggers, DB writes, or third-party exporters. Redact both by **key name** (case-insensitive exact + substring matching) and by **free-text regex** (for bearer tokens, JWTs, API key prefixes), while explicitly safelisting numeric telemetry keys so `prompt_tokens` and `total_tokens` aren't accidentally scrubbed.
- **In AgentForge**: `backend/app/observability/redaction.py` defines `_SAFE_TOKEN_METRIC_KEYS` alongside sensitive keys (`authorization`, `webhook_secret`, `groq_api_key`, etc.) and patterns for `Bearer`, `Basic`, `eyJ...` JWTs, `sk-ant-...`, `sk-lf-...`, and `pk-lf-...`. `LangfuseClient` also runs gracefully as a no-op when unconfigured so tracing never breaks startup or requests.

## 15. How do you structure nested tracing and rate limiting inside FastAPI/Starlette?

- **Answer**: Mind Starlette's **LIFO middleware execution order**: add `RateLimitMiddleware` before `RequestIDMiddleware` so `RequestIDMiddleware` wraps it and even `429` responses get an `X-Request-ID` header and structured JSON access log. Use Python `contextvars` (not thread locals) for `request_id`, `trace_id`, `user_id`, and span stacks so concurrent `asyncio` tasks never bleed context across requests.
- **In AgentForge**: `backend/app/observability/middleware.py` (`install_observability`) registers middleware in exact LIFO order and keys the sliding-window limiter (`120` req / `60s`) by `user_id`, SHA-256 bearer-token hash, or client IP—exempting health/OpenAPI paths. `tracer.py` uses `ContextVar` for `_current_trace_var` and `_current_span_stack_var`.
- **Scaling note**: An in-memory deque limiter works cleanly for single-instance free-tier deploys; horizontal scaling needs Redis/shared state.

## 16. How do you manage long conversations without blowing up context windows or forgetting earlier decisions?

- **Answer**: Pair a bounded **sliding short-term window** (enforcing both message count and token budget while anchoring leading `system` prompts) with **automatic overflow compaction** into a rolling summary persisted as a long-term memory. When retrieving past facts, blend semantic similarity with recency decay and importance so stale trivia doesn't outrank recent preferences.
- **In AgentForge**: `backend/app/memory/short_term.py` (`trim_window`) evicts the oldest non-system turns and folds them into `metadata["rolling_summary"]` + a `summary` row in `memories`. `backend/app/memory/long_term.py` scores recall with `0.78 * cosine + 0.14 * recency_boost (14-day half-life) + 0.08 * importance`.
- **Trade-off**: Summarization is lossy—exact verbatim snippets from evicted turns aren't preserved unless stored explicitly as high-importance `long` memories.

## 17. How do you catch silent prompt/model regressions before shipping changes?

- **Answer**: Treat prompts and model upgrades like code with versioned golden datasets, weighted rubric scoring (LLM-as-judge), historical trend tracking, and automated regression thresholds. Pair `eval_runs` with a deterministic fallback scorer so CI still executes offline when keys aren't present.
- **In AgentForge**: `backend/app/evals/runner.py` executes `agentforge_core` and `rag_grounding` datasets, scores with `0.40 * correctness + 0.30 * groundedness + 0.30 * relevance` (`judge.py`), and calls `check_regression()` against the prior run for the same dataset—flagging `regression_detected = True` whenever mean `overall` drops by more than `0.05`.
- **Pitfall to avoid**: Using the exact same small model to both generate and judge introduces self-preference bias; `_resolve_judge_tier()` automatically promotes `SMALL → MID` for judging.

## 18. When is a Generate → Critique → Revise loop or Multi-Agent Debate worth the extra token cost?

- **Answer**: Not for simple lookups or latency-sensitive chat. They pay off on **high-stakes synthesis, trade-off analysis, and offline eval quality tuning** where catching blind spots outweighs 3–6x token cost. Making the refiner opt-in (`use_refiner=true`) and logging `score_delta` lets you empirically verify whether critique actually improved quality.
- **In AgentForge**: `backend/app/evals/refiner.py` tracks `initial_scores`, `critique_points`, `revised_scores`, and `score_delta`. `backend/app/evals/debate.py` runs `1–5` bounded rounds of `proponent` vs `opponent` before an impartial `judge_tier` emits `DebateVerdict` (`winner`, `confidence`, `key_strengths`, `unresolved_risks`).

## 19. How do you make webhook-triggered AI automations idempotent and safe against spoofed requests?

- **Answer**: Authenticate the raw request bytes using constant-time HMAC-SHA256 verification (`hmac.compare_digest` to prevent timing attacks), fail closed when secrets or signatures are missing, redact secrets from API responses, and enforce a database-level `UNIQUE` constraint on `idempotency_key` so webhook retries return the original run instead of double-billing LLMs or spamming leads.
- **In AgentForge**: `backend/app/automations/security.py` verifies `X-Webhook-Signature`; `supabase/migrations/001_initial_schema.sql` enforces `automation_runs.idempotency_key TEXT NOT NULL UNIQUE`; `router.py` catches `DuplicateRecordError` and returns the existing run with `X-Idempotency-Replayed: true`.
- **Key insight**: Never rely on application-side "check-then-insert" alone for idempotency—it races under concurrent retries. Always let the DB `UNIQUE` constraint be the source of truth.

## 20. What would you change first to scale AgentForge from a single-instance free-tier deployment to 100k+ daily users?

- **Answer**: AgentForge's abstractions are already clean (`DatabaseBackend`, `LLMClient`, `ToolRegistry`), so the highest-leverage upgrades are operational:
  1. **Real distributed embeddings & pgvector tuning**: Enable `EMBEDDING_API_URL` (e.g., dense 384-dim sentence embeddings) and tune HNSW `ef_search` + partitioning per tenant/collection.
  2. **Shared state for middleware & breakers**: Move `RateLimitMiddleware` buckets, `ProviderHealthTracker` circuit breakers, and `_AUTOMATION_OWNERS` webhook lookup out of process memory into Redis / Postgres so multiple FastAPI replicas stay consistent.
  3. **Async worker queue for automations & evals**: Move long-running DAG steps, PDF ingestion, and multi-case eval runs off the HTTP request lifecycle onto a durable queue (Temporal, Celery, or Redis Streams) with dead-letter queues and real cron scheduling.
  4. **Strict automated security & load evals**: Add adversarial prompt-injection red-team suites to `evals/datasets/`, cross-tenant RLS integration tests against real Postgres, and streaming backpressure/load tests for `/api/agents/stream`.

---

## 21. Why distinguish Postgres error codes `23505` and `23503` on HTTP `409` in `SupabaseDatabase`?

- **Answer**: PostgREST maps multiple constraint violations to HTTP `409 Conflict`. Treating every `409` as an idempotency collision would silently swallow foreign-key errors (`23503`) as `DuplicateRecordError`, causing callers like the automation engine to falsely return `"replayed"` instead of surfacing a real referential-integrity bug.
- **In AgentForge**: `SupabaseDatabase._raise_for_status()` inspects the Postgres error code—raising `DuplicateRecordError` specifically for `23505` (unique violation) and `DatabaseError` for `23503` (FK violation) or other conflicts.

## 22. How do you handle free-tier LLM `429` rate limits, `502/503/504` cold starts, and timeouts cleanly?

- **Answer**: Classify transient upstream failures as `retryable=True`, parse `Retry-After` headers when available, scrub any sensitive headers/tokens from error strings, and surface actionable guidance to both the fallback router and the frontend UI.
- **In AgentForge**: `backend/app/llm/providers.py` (`_parse_retry_after`, `_build_http_error`, `_build_timeout_error`) marks `408`, `429`, `500`, `502`, `503`, `504`, and `httpx.TimeoutException` as `retryable=True` with `redact_text`-scrubbed messages, while `401`/`403` fail fast. On the UI, `frontend/src/components/StatusBanner.tsx` detects 429s and cold-start timeouts and renders user-friendly retry banners.

## 23. Why does `db_read` in the ReAct toolset strip fields and block the `users` table even though it's already scoped by `user_id`?

- **Answer**: Least privilege and defense in depth. Even within a user's own rows, an LLM agent should never read `webhook_secret`, `embedding` vectors (huge token waste), or credential-like fields (`password_hash`, `api_key`, `access_token`), because those values could enter the LLM context window and leak into tool outputs or traces.
- **In AgentForge**: `backend/app/react/tools.py` restricts `db_read` to 9 `READABLE_TABLES` (excluding `users`) and strips `_SENSITIVE_FIELD_NAMES` from every returned record.

## 24. How do you prevent Cross-Origin browsers from dropping custom rate-limit or idempotency headers?

- **Answer**: Browsers hide non-CORS-safelisted response headers (`X-Request-ID`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, `X-Idempotency-Replayed`) from `fetch()` unless the backend explicitly lists them in `Access-Control-Expose-Headers` **and** CORS middleware wraps the rate-limiter/error handlers.
- **In AgentForge**: `backend/app/main.py` calls `install_observability(app)` *before* `app.add_middleware(CORSMiddleware, ...)` so Starlette's LIFO execution wraps rate-limit 429s in CORS headers, and `RateLimitMiddleware` emits `X-RateLimit-Reset` on both `200` and `429` responses.

## 25. Why use deterministic UUIDv5 IDs in `scripts/seed.py`?

- **Answer**: Random `uuid4()` IDs make seed scripts non-idempotent—running `seed.py` twice would duplicate documents, chunks, leads, and traces. Deterministic `uuid5` derived from `(namespace, user_id, stable_key)` guarantees repeated runs skip existing records cleanly (`inserted=0, skipped=33`) across both `InMemoryDatabase` and live Supabase.
- **In AgentForge**: `scripts/seed.py` reuses the real ingestion, embedding, and security modules (`app.rag.ingestion`, `app.memory.embeddings`) with deterministic UUIDv5 keys.

## 26. How does `generate_structured()` handle models that wrap JSON in markdown fences or prose?

- **Answer**: Even with `"Return ONLY JSON"`, smaller open-weights models frequently emit ` ```json ... ``` ` blocks or introductory prose. Failing on the first fence wastes a full retry round-trip.
- **In AgentForge**: `strip_code_fences()` in `backend/app/llm/structured.py` extracts fenced JSON first, then falls back to slicing between outermost `{ ... }` or `[ ... ]` before calling `response_model.model_validate_json()`. Only genuine syntax/schema errors trigger an error-feedback retry.

## 27. Why enforce a single schema source of truth (`schemas.py` + `types/api.ts`) across 7 parallel domain modules?

- **Answer**: In multi-module systems, drift between backend Pydantic models and frontend TypeScript interfaces—or subtle field renames between RAG, ReAct, and Observability—breaks integration late. Locking Stage 0 contracts (`backend/app/core/schemas.py`, `frontend/src/types/api.ts`, `docs/API.md`) before domain work lets all 7 modules integrate cleanly with zero adapter glue.
- **In AgentForge**: All 40 paths / 49 OpenAPI operations wired into `main.py` share one schema contract, verified end-to-end by `backend/tests/integration/test_full_app_e2e.py`.

## 28. Why does `EvalRunner` promote `SMALL` to `MID` when acting as an LLM-as-judge?

- **Answer**: Using the same small model to both generate an answer and judge its own correctness introduces self-preference bias and weak error detection on subtle grounding mistakes.
- **In AgentForge**: `backend/app/evals/runner.py` (`_resolve_judge_tier`) automatically promotes `ModelTier.SMALL` to `ModelTier.MID` for judging, while keeping `MID` and `LARGE` as-is and falling back to `_score_lexical_fallback` when offline.

## 29. How does `supabase/migrations/001_initial_schema.sql` avoid N+1 round-trips during hybrid RAG retrieval?

- **Answer**: Instead of fetching top-K vector rows and top-K full-text rows over HTTP to Python and fusing there, pushing both CTEs into one PostgreSQL function (`match_chunks_hybrid`) using the HNSW `vector(384)` index and `tsv` GIN index computes RRF (`1 / (rrf_k + rank)`) inside Postgres in a single PostgREST RPC call.
- **In AgentForge**: `retrieval.py` delegates to `db.hybrid_search()` (`match_chunks_hybrid`) on Supabase and uses `reciprocal_rank_fusion()` over `InMemoryDatabase` locally.

## 30. How do you ensure test suites never accidentally pass locally because of `.env` or fail in CI without `.env`?

- **Answer**: Isolate environment-sensitive tests explicitly. A `/health` test that asserts `database_backend == "memory"` will fail on a developer machine whose `.env` points to Supabase, and timestamp-ordered tests can tie on fast Windows clocks (`created_at` microsecond collisions).
- **In AgentForge**: `backend/tests/core/test_auth_health.py` and `backend/tests/evals/test_runner_and_debate.py` isolate env/timestamps, and `backend/tests/integration/test_phase1_regressions.py` audits `.gitignore` and tracked files to ensure no real `nvapi-`, `gsk_`, or `sk-ant-` keys ever enter git.
