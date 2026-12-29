# AgentForge — Known Limitations & Production Roadmap

An honest engineering inventory of AgentForge's current architectural boundaries, why those trade-offs were chosen for a free-tier-first platform, and the concrete next steps to harden them for high-scale production.

---

## 1. Per-Worker In-Memory Rate Limiter & Circuit Breakers
- **Current behavior**: `RateLimitMiddleware` (`backend/app/observability/middleware.py`) stores sliding-window `deque` timestamps in process memory, `ProviderHealthTracker` (`backend/app/router/service.py`) stores circuit-breaker failure counts in a thread-safe in-memory dict, and `_AUTOMATION_OWNERS` (`backend/app/automations/router.py`) caches webhook owner mappings in memory.
- **Impact**: Works cleanly on single-instance free-tier deployments (Render free web service, local Docker), but multiple uvicorn workers or horizontal replicas will not share rate-limit quotas or open-circuit states, and webhook owner lookup falls back to requiring Bearer auth if the process restarts before the automation is loaded.
- **Next step**: Back rate-limit counters and circuit-breaker state with Redis (e.g., Upstash free tier) and resolve automation ownership via a service-role/RPC lookup on `automations` in Supabase.

## 2. Deterministic 384-Dim Feature-Hash Embeddings vs. Dense Neural Embeddings
- **Current behavior**: By default (`EMBEDDING_API_URL` unset), `backend/app/rag/embeddings.py` and `backend/app/memory/embeddings.py` compute L2-normalized 384-dim vectors via signed feature hashing over word unigrams, bigrams, and character n-grams.
- **Impact**: Zero heavy ML dependencies (no PyTorch/ONNX), deterministic tests, and instant startup—but lexical hashing cannot match true synonyms (e.g., *"automobile"* vs *"car"*) or cross-lingual phrasing the way a transformer embedding model does.
- **Next step**: Set `EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, and `EMBEDDING_MODEL` to an OpenAI-compatible 384-dim embedding endpoint (or `BAAI/bge-small-en-v1.5` inference API) so `embed_texts()` upgrades seamlessly without altering `vector(384)` in `supabase/migrations/001_initial_schema.sql`.

## 3. Single-Process SSE & Step-Level Token Chunking
- **Current behavior**: `/api/agents/stream` (`backend/app/react/router.py` + `streaming.py`) emits real `text/event-stream` events (`step`, `tool_call`, `token`, `approval_required`, `done`, `error`), but awaits full `generate_structured()` responses per ReAct step and chunks the final answer into `token` frames rather than streaming raw upstream vendor SSE deltas.
- **Impact**: Reliable structured JSON parsing and loop detection on every step, at the cost of a slightly longer pause before the first `token` frame on slow `large` tier models.
- **Next step**: Add streaming `astream()` support to `LLMProvider` (`backend/app/llm/providers.py`) for final-answer synthesis while keeping `generate_structured()` for tool-decision steps.

## 4. No Built-In Background Cron Daemon
- **Current behavior**: `backend/app/automations/scheduler.py` provides a full pure-Python 5-field cron parser, validator, and `next_run_time` previewer, and `workflow.py` executes DAGs on manual or webhook triggers. However, there is no always-on background scheduler loop polling `schedule` automations.
- **Impact**: Free-tier serverless/web dynos sleep when idle, so an in-process cron loop would miss ticks.
- **Next step**: Trigger `POST /api/automations/webhook/{automation_id}` from an external scheduler (GitHub Actions `schedule`, Supabase `pg_cron`, or Render Cron Jobs) with `X-Webhook-Signature`.

## 5. Free-Tier Cold Starts & Upstream Rate Limits
- **Current behavior**: Render free-tier services spin down after 15 minutes of inactivity (30–50s cold-start on first request). Free-tier LLM APIs (Groq, NVIDIA NIM) also enforce strict RPM/TPM limits (`429`).
- **Impact**: First request after idle may time out if a client uses an aggressive timeout; bursty traffic can hit `429`.
- **Mitigation already built in**: `backend/app/llm/providers.py` marks `429`/`502`/`503`/`504`/timeouts as `retryable=True` with `Retry-After` parsing so `RouterService` falls back across tiers, and `frontend/src/components/StatusBanner.tsx` surfaces clear cold-start and rate-limit recovery UI.
- **Next step**: Upgrade to an always-on instance or add an external `/health` keep-alive ping where appropriate.

## 6. Regex/Heuristic Prompt-Injection Guard & Offline Lexical Fallbacks
- **Current behavior**: `backend/app/rag/security.py` uses compiled regex patterns (`instruction_override`, `role_hijack`, `system_exfiltration`, `delimiter_breakout`), and `grounding.py` / `evals/judge.py` use token-overlap + numeric-literal checks when no LLM key is configured.
- **Impact**: Fast (<1 ms) and effective against common injection templates and fabricated numbers, but novel obfuscated/encoded prompt injections or subtle semantic paraphrases can evade regex/lexical heuristics.
- **Next step**: Layer an LLM-based classifier or dedicated prompt-guard model on top of the regex fast-path, and run `evals` with a configured `MID`/`LARGE` judge in staging/CI.

## 7. Real Postgres/pgvector Migration Testing in CI
- **Current behavior**: `pytest` runs against `InMemoryDatabase` in CI so the suite executes in seconds with zero external services.
- **Impact**: `InMemoryDatabase` mirrors RLS, `DuplicateRecordError`, cosine similarity, and keyword search behaviorally, but does not execute PostgreSQL's `tsvector` SQL syntax or `pgvector` HNSW RPCs directly.
- **Next step**: Add a CI job with a `pgvector/pgvector:pg16` service container that applies `supabase/migrations/001_initial_schema.sql` and runs smoke tests against `SupabaseDatabase` / Postgres.
