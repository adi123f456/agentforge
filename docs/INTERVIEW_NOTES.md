# AgentForge — Senior & Staff AI Engineering Interview Notes

Twenty realistic system-design, reliability, security, and evaluation interview questions with concrete answers grounded in AgentForge's actual implementation, trade-offs, and file paths.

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
