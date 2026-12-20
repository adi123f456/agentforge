# AgentForge Architecture Guide

This document explains how AgentForge's eight subsystems work in plain, straightforward language—grounded directly in the real codebase—along with Mermaid diagrams showing data and control flow.

> **Core design principle**: Every subsystem runs cleanly **with zero external keys** (via `InMemoryDatabase`, deterministic 384-dim embeddings, and offline fallbacks) while swapping seamlessly to **Supabase (Postgres + pgvector + Auth)**, **Groq / NVIDIA NIM / Anthropic Claude**, and **Langfuse** through environment configuration.

---

## Shared Foundation (Stage 0)

- **Single schema source of truth**: `backend/app/core/schemas.py` (Pydantic v2), mirrored in `frontend/src/types/api.ts`.
- **Dual-mode persistence (`backend/app/core/database.py`)**: `DatabaseBackend` is implemented by `SupabaseDatabase` (async PostgREST + pgvector RPCs) and `InMemoryDatabase` (async-safe store enforcing `user_id` isolation, unique `idempotency_key`, cosine similarity, and keyword search).
- **Unified LLM layer (`backend/app/llm/`)**: `LLMClient` routes `small` (Groq), `mid` (NVIDIA NIM), and `large` (Anthropic Claude) behind one async `LLMProvider` interface. `generate_structured()` injects the target Pydantic JSON schema, strips markdown code fences safely, validates output, and feeds exact `ValidationError` messages back to the model up to `max_retries=3` (4 total attempts).
- **Fail-closed auth (`backend/app/core/auth.py`)**: `get_current_user` verifies `Authorization: Bearer <jwt>` using HS256 (`SUPABASE_JWT_SECRET`) or live Supabase `/auth/v1/user` introspection. Unauthenticated access is allowed only when **both** `APP_ENV=development` and `DEV_AUTH_BYPASS=true`.

---

## 1. ReAct Agent Loop & Loop Detection

**Files**: `backend/app/react/{tools.py, loop.py, streaming.py, router.py}`

Instead of letting an LLM call arbitrary functions directly, AgentForge wraps reasoning in a bounded **Thought → Action → Observation** loop (`backend/app/react/loop.py`).

### How it works
1. **Explicit tool allowlist (`ToolRegistry`)**: Only tools in `DEFAULT_ALLOWED_TOOLS` (`web_search`, `calculator`, `db_read`, `rag_search`, `send_email_draft`) can ever run. Callers can narrow this list via `enabled_tools`, never expand it. Each tool defines JSON Schema parameters, strict type/enum/unknown-arg validation, and async execution timeouts.
2. **Safe built-in tools**:
   - `calculator`: Parses expressions with Python's `ast` module—zero `eval()` or `exec()`. Rejects imports, attribute access, booleans, comprehensions, unknown symbols, expressions over `500` chars or `100` AST nodes, and exponent bombs (`_MAX_EXPONENT = 1000`, `_MAX_MAGNITUDE = 1e150`).
   - `db_read`: Strictly read-only allowlist over 9 user-scoped tables (`READABLE_TABLES`), explicitly blocking `users` and stripping sensitive keys (`webhook_secret`, `embedding`, `password`, `api_key`, etc.).
   - `rag_search`: Standalone hybrid keyword + vector RRF query against `chunks` scoped to `user_id` (zero cross-imports into `app.rag`).
   - `web_search`: Queries DuckDuckGo's Instant Answer API via async `httpx` with graceful offline/429 handling.
   - `send_email_draft`: Flagged `requires_approval=True` to trigger Human-in-the-Loop pausing.
3. **Structured action parsing**: Each turn calls `generate_structured()` with `ReActDecision` (`thought`, `action: "tool" | "final"`, `tool_name`, `tool_args`, `final_answer`), falling back to a deterministic heuristic planner when no API key is configured.
4. **Loop detection (`LoopDetector`)**: Before executing a tool, `LoopDetector` computes a canonical signature from `(tool_name, canonical_args)`. It stops the loop and synthesizes from gathered observations if it sees either:
   - **Exact repeat**: the same canonical signature already appeared in history.
   - **Oscillation (`A → B → A → B`)**: the last 4 calls alternate between two distinct signatures.
5. **Bounded execution & streaming**: Hard-capped by `AgentRunRequest.max_steps` (default `6`, range `1–20`). `/api/agents/stream` emits typed SSE frames (`step`, `tool_call`, `token`, `approval_required`, `done`, `error`) formatted by `streaming.py`.

```mermaid
flowchart TD
    Start["POST /api/agents/run or /stream"] --> Init["Initialize ToolRegistry + LoopDetector\n(step_index = 0)"]
    Init --> CheckMax{"step_index < max_steps?"}
    CheckMax -- "No" --> Synth["Synthesize final answer\nfrom gathered observations"]
    CheckMax -- "Yes" --> Decide["LLM generate_structured(ReActDecision)\nor heuristic fallback"]
    Decide --> IsFinal{"action == 'final'?"}
    IsFinal -- "Yes" --> Done["Emit done / AgentRunResponse"]
    IsFinal -- "No" --> LoopChk{"LoopDetector:\nrepeat or A-B-A-B cycle?"}
    LoopChk -- "Yes" --> Synth
    LoopChk -- "No" --> RiskChk{"tool.requires_approval?"}
    RiskChk -- "Yes" --> Pause["Persist ApprovalRecord\n(status='pending', paused_state JSONB)\nEmit approval_required"]
    RiskChk -- "No" --> Exec["Validate args & execute tool\nwith async timeout"]
    Exec --> Obs["Record observation & step"]
    Obs --> Next["step_index += 1"] --> CheckMax
    Synth --> Done
```

---

## 2. RAG Pipeline: Ingestion, Hybrid Retrieval, RRF, Rerank, Grounding & Injection Defense

**Files**: `backend/app/rag/{embeddings.py, ingestion.py, security.py, retrieval.py, grounding.py, agent.py, router.py}`

AgentForge treats uploaded documents as **untrusted data** and refuses to invent answers when evidence is weak.

### Ingestion pipeline
1. **Validation**: `ingestion.py` sanitizes filenames against path traversal, checks allowed extensions (`.pdf`, `.txt`, `.md`) and MIME types, and enforces a `10 MB` cap (`MAX_FILE_SIZE_BYTES`).
2. **Page-aware parsing**: PDFs use `pypdf` preserving true 1-based page numbers; TXT respects `\f` form-feed page breaks; MD maps cleanly to page segments.
3. **Sliding-window chunking**: Splits text into `800`-character chunks with `150`-character overlap, preserving `page_number`, `char_start`, and `char_end`.
4. **Injection scan & embedding**: Every chunk is scanned by `security.scan_text()` (storing injection flags in `metadata`) and embedded into a 384-dim L2-normalized vector via `embeddings.embed_texts()` (local signed feature-hashing over word unigrams, bigrams, and char n-grams by default; optional remote OpenAI-compatible hook via `EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`).
5. **Storage**: Saves `documents` and `chunks` via `get_db()`. In Supabase, `chunks` maintains a generated English `tsv` `tsvector` column (GIN index) and `embedding vector(384)` (HNSW cosine index, `m=16`, `ef_construction=64`).

### Query & defense pipeline
1. **Query injection guard**: `scan_text(query)` detects `instruction_override`, `role_hijack`, `system_exfiltration`, and `delimiter_breakout` patterns. If `risk_score >= 0.5` (`is_high_risk`), the query is blocked immediately before retrieval or LLM execution.
2. **Hybrid retrieval (`retrieval.py`)**:
   - **Vector search**: Cosine similarity against `chunks.embedding`.
   - **Lexical search**: Postgres `tsvector` / keyword search re-scored with BM25 (`k1=1.5`, `b=0.75`).
   - **Reciprocal Rank Fusion (RRF)**: Combines both rankings using `1 / (rrf_k + rank)` with default `rrf_k = 60` (delegated to the `match_chunks_hybrid` SQL RPC on Supabase).
3. **Lightweight reranking**: Produces final chunk score `0.40 * lexical_signal + 0.35 * vector_score + 0.25 * norm_rrf`, where `lexical_signal = 0.78 * term_coverage + 0.22 * phrase_bonus`.
4. **Relevance gate**: If the top chunk fails `rerank_score >= 0.22` AND (`term_coverage >= 0.25` or `vector_score >= 0.30`), returns **exact** `"Not found in the uploaded documents."` with empty citations.
5. **Untrusted context framing**: `delimit_untrusted_context()` escapes any forged closing tags (`</untrusted_document_context>`, `<|im_end|>`, `[INST]`, etc.) and wraps chunks in `<untrusted_document_context><chunk ...>...</chunk></untrusted_document_context>`. Document-level injection flags are surfaced in `grounding.rationale`.
6. **Grounding check (`grounding.py`)**: Verifies every factual claim via `generate_structured(..., GroundingResult)`, falling back to `verify_grounding_deterministic()` (requires `>= 0.55` content-token overlap **and** every numeric literal in a claim to appear in the source chunks). Ungrounded answers also fall back to `"Not found in the uploaded documents."`

```mermaid
flowchart LR
    Q["User Query"] --> Guard{"scan_text(query)\nrisk_score >= 0.5?"}
    Guard -- "Yes" --> Block["Blocked response\n(provider='guardrail')"]
    Guard -- "No" --> Par1["Vector Search\n(384-dim cosine / HNSW)"]
    Guard -- "No" --> Par2["Keyword Search\n(BM25 / GIN tsvector)"]
    Par1 --> RRF["RRF Fusion\n1 / (60 + rank)"]
    Par2 --> RRF
    RRF --> Rerank["Rerank\n0.40 lexical + 0.35 vec + 0.25 RRF"]
    Rerank --> Gate{"Passes\nrelevance gate?"}
    Gate -- "No" --> NF["'Not found in the uploaded documents.'"]
    Gate -- "Yes" --> Frame["delimit_untrusted_context()\n(escape forged tags)"]
    Frame --> Gen["Synthesize with\n[doc: file, p.N] rules"]
    Gen --> Ground{"verify_grounding()\nLLM or deterministic"}
    Ground -- "Ungrounded" --> NF
    Ground -- "Grounded" --> Resp["RAGQueryResponse\n+ Citations + warnings"]
```

---

## 3. HITL Pause/Resume Persisted State Lifecycle

**Files**: `backend/app/memory/hitl.py`, `backend/app/react/loop.py`, `backend/app/automations/leads.py`

High-impact actions (like `send_email_draft` or outbound lead emails) never execute silently. They pause cleanly, persist their full resumption state in the `approvals` table, and survive server restarts.

### Risk classification (`RISK_POLICIES`)
`backend/app/memory/hitl.py` maps known tools to `low`, `medium`, `high`, or `critical`:
- **Low (no approval)**: `calculator`, `rag_search`, `db_read`, `web_search`
- **Medium (approval required)**: `http_post`, `publish_webhook`, `file_write`
- **High (approval required)**: `send_email_draft`, `send_email`
- **Critical (approval required)**: `delete_record`, `execute_sql`, `shell_exec`, `update_billing`
- **Unknown tools**: Fail closed to `high` risk requiring human approval. Destructive argument keywords (e.g., `drop `, `truncate `) escalate risk further.

### One-shot state transitions & restart-safe resume
- Pending approvals start in `status = "pending"` with `paused_state` JSONB storing the agent prompt, step history, loop-detector signatures, and pending tool invocation.
- `process_action()` enforces a **strict one-shot transition** from `pending` to `approved`, `rejected`, or `edited` (attempting to resolve a non-pending approval returns HTTP `409`).
- When action is `edit`, reviewers supply validated `edited_args` JSON (which replaces the original `tool_args` when resumed).
- `POST /api/agents/resume/{approval_id}` reloads `paused_state` purely from the database—so you can restart the FastAPI process while an approval is pending and still resume seamlessly.

```mermaid
sequenceDiagram
    actor User
    participant Agent as ReAct Loop (/api/agents)
    participant DB as DatabaseBackend (approvals)
    participant Rev as Reviewer UI (/approvals)

    User->>Agent: Prompt triggering send_email_draft
    Agent->>Agent: Tool requires_approval = True
    Agent->>DB: INSERT approvals (status='pending', paused_state, tool_args)
    Agent-->>User: status='paused_for_approval' + approval_required SSE

    Note over Agent,DB: Process may restart safely here — state lives in DB

    Rev->>DB: GET /api/approvals?status=pending
    alt Approve
        Rev->>DB: POST /api/approvals/{id}/action {action:'approve'}
        DB-->>Rev: status='approved'
    else Edit Args
        Rev->>DB: POST /api/approvals/{id}/action {action:'edit', edited_args:{...}}
        DB-->>Rev: status='edited'
    else Reject
        Rev->>DB: POST /api/approvals/{id}/action {action:'reject', reviewer_note}
        DB-->>Rev: status='rejected'
    end

    User->>Agent: POST /api/agents/resume/{id}
    Agent->>DB: load_resumable_state(id)
    alt Approved or Edited
        Agent->>Agent: Execute tool with approved/edited_args & finish loop
    else Rejected
        Agent->>Agent: Inject rejection observation & synthesize safely
    end
    Agent-->>User: AgentRunResponse (status='completed')
```

---

## 4. Semantic Cost Router: Classifier, Savings Math & Fallback Logic

**Files**: `backend/app/router/{pricing.py, classifier.py, service.py, router.py}`, `backend/app/llm/providers.py`

Running every prompt on a frontier model wastes money and latency. AgentForge classifies each prompt's difficulty and routes it to the cheapest capable tier.

### Difficulty classification (`classifier.py`)
1. Scores prompts deterministically on `[0.0, 1.0]` using length/token count, high-complexity keywords (`architecture`, `distributed`, `deadlock`, `threat model`, `formal proof`, `multi-agent`), moderate keywords (`explain`, `compare`, `implement`, `debug`, `workflow`), code/SQL/traceback regexes, structured JSON/Pydantic cues, math symbols, multi-step patterns, and tool-use indicators.
2. Maps score thresholds to `DifficultyLevel` and `ModelTier`:
   - `< 0.30` → `simple` (`easy`) → `small` (Groq `llama-3.1-8b-instant`)
   - `0.30–0.62` → `moderate` (`medium`) → `mid` (NVIDIA NIM `meta/llama-3.1-70b-instruct`)
   - `>= 0.62` → `complex` (`hard`) → `large` (Anthropic `claude-3-5-sonnet-latest`)
3. On ambiguous boundary bands (`0.24–0.37` and `0.55–0.69`), an optional `small`-tier LLM tie-breaker refines the decision (with graceful deterministic fallback).
4. Callers can always override selection with `preferred_tier`.

### Fallback chains & circuit breaker (`service.py`)
- Ordered fallback chains keep requests alive during provider outages or quota exhaustion:
  - `large → mid → small`
  - `mid → small → large`
  - `small → mid → large`
- `ProviderHealthTracker` tracks successes, failures, rolling latency samples (`max=50`), and consecutive failures per tier. After **`3` consecutive failures** (`failure_threshold=3`), the circuit opens for **`60.0s`** (`cooldown_seconds=60.0`). Once the cooldown expires, a half-open probe lets traffic test recovery.

### Cost & baseline savings math (`pricing.py`)
List-price equivalents (`MODEL_PRICING_PER_1M` in `backend/app/llm/providers.py`):
- `llama-3.1-8b-instant` (`small`): `$0.05` / `$0.08` per 1M input/output tokens
- `meta/llama-3.1-70b-instruct` (`mid`): `$0.35` / `$0.40` per 1M input/output tokens
- `claude-3-5-sonnet-latest` (`large`): `$3.00` / `$15.00` per 1M input/output tokens

For every persisted cost record (stored in `traces` per `user_id`), `calculate_baseline_cost()` computes what the exact same tokens would have cost on `claude-3-5-sonnet-latest`, and `calculate_savings()` reports `savings_usd` (clamped `>= 0.0`) and `savings_pct`.

```mermaid
flowchart TD
    P["Incoming Prompt"] --> Pref{"preferred_tier\nprovided?"}
    Pref -- "Yes" --> Select["Use preferred_tier"]
    Pref -- "No" --> Det["Deterministic Scorer\n(keywords, code, JSON, math, length)"]
    Det --> Band{"Score in borderline\n(0.24-0.37 or 0.55-0.69)?"}
    Band -- "Yes (if LLM configured)" --> Tie["Small-tier LLM\ntie-breaker"] --> Select
    Band -- "No" --> Map["<0.30 small | 0.30-0.62 mid | >=0.62 large"] --> Select

    Select --> CB{"Circuit open on\nprimary tier?"}
    CB -- "No" --> CallP["Call primary provider"]
    CallP -- "OK" --> Log["Record latency, tokens,\ncost vs large baseline"]
    CallP -- "Retryable error\n(408/429/5xx)" --> Fail["Increment consecutive_failures\n(open circuit at 3)"]
    CB -- "Yes" --> FB["Walk fallback chain\n(e.g., large -> mid -> small)"]
    Fail --> FB
    FB --> Log
```

---

## 5. Observability: Tracing, Langfuse, Secret Redaction & Rate Limiting

**Files**: `backend/app/observability/{middleware.py, logging.py, redaction.py, tracer.py, langfuse_client.py, router.py}`

Every HTTP request and agent workflow leaves a redacted, structured, inspectable trail.

### Middleware stack (`install_observability`)
Starlette runs middleware LIFO, so `install_observability(app)` registers `RateLimitMiddleware` inside `RequestIDMiddleware`:
1. **`RequestIDMiddleware`**: Sanitizes or generates `X-Request-ID`, binds it to `contextvars`, echoes it on responses, and emits single-line UTC JSON access logs with method, path, status, latency, and client IP.
2. **`RateLimitMiddleware`**: Async in-memory sliding-window limiter (`120` requests / `60s` default) keyed by `user_id`, SHA-256 fingerprint of bearer token, or client IP. Exempts `/health`, `/api/observability/health`, `/docs`, `/redoc`, and `/openapi.json`. Exceeding the window returns HTTP `429` with `ApiError`, `Retry-After`, and `X-RateLimit-*` headers.
3. **Uniform error handlers**: Converts FastAPI/Starlette `HTTPException`, `422` validation errors, and unhandled `500` exceptions into redacted `ApiError` JSON (never leaking stack traces in production).

### Tracing & Langfuse export
- `start_trace(...)` and `start_span(...)` async context managers track nested `parent_id` hierarchies, wall-clock `latency_ms`, token counts, USD cost, provider/model metadata, and errors without swallowing exceptions.
- `span_type="agent"` is normalized to `SpanRecord.span_type="workflow"` while preserving `original_span_type="agent"` in `output_data`.
- Completed traces persist to `traces` via `get_db()` and optionally ship via `LangfuseClient` to `/api/public/ingestion` using HTTP Basic auth (`trace-create`, `generation-create`, `span-create` batches). When Langfuse keys are absent, it cleanly returns `LangfuseExportResult(exported=False, reason="langfuse_not_configured")`.

### Recursive secret redaction (`redaction.py`)
Before anything hits stdout logs, Postgres, or Langfuse:
- Masks exact sensitive keys (`authorization`, `api_key`, `secret`, `webhook_secret`, `cookie`, `jwt`, `groq_api_key`, `nim_api_key`, `anthropic_api_key`, `supabase_service_role_key`, etc.) while preserving numeric token metrics (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- Scrubs inline patterns inside free text: `Bearer`/`Basic` headers, JWTs (`eyJ...`), Anthropic (`sk-ant-...`), and Langfuse (`sk-lf-...`, `pk-lf-...`) keys.

```mermaid
flowchart LR
    Req["HTTP Request"] --> RID["RequestIDMiddleware\n(X-Request-ID + contextvars)"]
    RID --> RL["RateLimitMiddleware\n(120 req / 60s sliding window)"]
    RL -- "Exceeded" --> E429["429 ApiError\n+ Retry-After"]
    RL -- "Allowed" --> Route["Domain Route\nstart_trace / start_span"]
    Route --> Redact["redaction.py\n(mask keys, JWTs, API tokens)"]
    Redact --> JSONLog["JSON stdout logs"]
    Redact --> DB[("traces table\n(spans JSONB)")]
    Redact -.->|"If configured"| LF["Langfuse REST\n/api/public/ingestion"]
```

---

## 6. Memory: Short-Term Windowing, Long-Term Recall & Isolation

**Files**: `backend/app/memory/{embeddings.py, short_term.py, long_term.py, router.py}`

AgentForge separates live conversation turns from durable semantic memory so token usage stays bounded and users never see each other's data.

- **Short-term sliding window (`short_term.py`)**: Stores threads in `conversations`. `trim_window()` keeps leading `system` messages anchored and retains the newest turns fitting inside both `max_messages` and `max_tokens`. Overflowing turns are automatically summarized via `LongTermMemoryManager.summarize_conversation()` (LLM-backed with extractive fallback) and stored into `memories` plus `metadata["rolling_summary"]`.
- **Long-term semantic recall (`long_term.py`)**: Persists `short`, `long`, and `summary` entries in `memories` with deterministic 384-dim embeddings (SHA-256 signed word unigrams/bigrams + char 3–5-grams). Recall ranks candidates with a blended score:
  - `0.78` × cosine similarity
  - `0.14` × exponential recency boost (`half_life_days = 14.0`)
  - `0.08` × explicit importance (`0.0–1.0`)
- **Multi-layer tenant isolation**:
  1. Postgres RLS policies (`auth.uid() = user_id`) on both `conversations` and `memories` (plus `match_memories` RPC filtering).
  2. `InMemoryDatabase` ownership checks on every read, write, update, delete, and vector search.
  3. Defense-in-depth `user_id` filtering inside `LongTermMemoryManager` on returned records.

```mermaid
flowchart TD
    Msg["New Conversation Turn"] --> ST["Short-Term Window\n(max_messages + max_tokens)"]
    ST --> Fit{"Window\noverflows?"}
    Fit -- "No" --> SaveC["Update conversations row\n(user_id scoped)"]
    Fit -- "Yes" --> Evict["Evict oldest non-system turns"]
    Evict --> Sum["summarize_conversation()\n(LLM or extractive fallback)"]
    Sum --> Roll["Update metadata['rolling_summary']"]
    Sum --> LT[("memories table\ntype='summary', vector(384)\nRLS: auth.uid() = user_id")]
    Roll --> SaveC

    Query["Memory Search Query"] --> Emb["384-dim SHA-256\nngram embedding"]
    Emb --> Rank["Hybrid Score:\n0.78 cosine + 0.14 recency + 0.08 importance"]
    LT --> Rank
```

---

## 7. Eval Judge, Critique/Revise Loop & Multi-Agent Debate

**Files**: `backend/app/evals/{datasets.py, judge.py, refiner.py, runner.py, debate.py, router.py}`

Prompt and model changes are measured quantitatively rather than judged by vibes.

### Automated evaluations & regression checks
- **Datasets (`datasets.py`)**: Ships two Pydantic-validated JSON suites under `backend/app/evals/datasets/`:
  - `agentforge_core.json` (6 cases covering RAG, tiers, auth, HITL, idempotency, RLS)
  - `rag_grounding.json` (5 cases covering numeric precision, retry codes, `vector(384)`, structured retries, abstention)
- **LLM-as-judge (`judge.py`)**: Scores each case using `generate_structured(..., JudgeEvaluation)` across `correctness`, `groundedness`, `completeness`, and `relevance`. Overall score formula:
  `overall = 0.40 * correctness + 0.30 * groundedness + 0.30 * relevance`
  (Completeness is tracked in `summary.mean_completeness` and per-case metadata to stay strictly aligned with `EvalScores`.) If no LLM key is configured, it switches transparently to `_score_lexical_fallback` (token overlap F1) tagged `[lexical_fallback]`.
- **Optional Generate → Critique → Revise loop (`refiner.py`)**: When enabled (`use_refiner=true` or `?refine=true`), generates an initial draft, critiques gaps into `CritiquePayload`, revises the draft, scores both, and records `score_delta`.
- **Regression detection (`runner.py`)**: `check_regression()` compares the new run's mean `overall` score against the latest previous run on the same dataset for that user. A drop exceeding `DEFAULT_REGRESSION_THRESHOLD = 0.05` flags `regression_detected: true` inside `summary`.

### Multi-agent Debate (`debate.py`)
Runs `1–5` structured rounds between a `proponent` advocate and an `opponent` critic (with optional neutral `RoundSynthesis` notes), then calls a separate `judge_tier` agent to emit a validated `DebateVerdict` (`winner: "proponent" | "opponent" | "draw"`, `confidence`, `summary`, `key_strengths`, `unresolved_risks`). Includes a deterministic offline fallback for zero-key demos.

```mermaid
flowchart LR
    subgraph Eval ["Evaluation & Refinement Pipeline"]
        DS["Dataset Case\n(agentforge_core / rag_grounding)"] --> Draft["Initial Draft"]
        Draft --> Crit["Critique\n(optional refiner)"]
        Crit --> Rev["Revised Answer"]
        Rev --> Judge["LLM-as-Judge\n0.40 corr + 0.30 grnd + 0.30 rel\n(or lexical_fallback)"]
        Judge --> Reg{"Drop > 0.05\nvs prior run?"}
        Reg -- "Yes" --> Flag["regression_detected = true"]
        Reg -- "No" --> Save["Persist eval_runs\n+ trend points"]
    end

    subgraph Debate ["Multi-Agent Debate (1-5 rounds)"]
        T["Topic + Context"] --> Pro["Proponent Turn"]
        T --> Opp["Opponent Turn"]
        Pro --> Syn["Round Synthesis"]
        Opp --> Syn
        Syn --> DJ["Impartial Judge\n(DebateVerdict JSON)"]
    end
```

---

## 8. Automation DAG, Idempotency & Lead Qualification Pipeline

**Files**: `backend/app/automations/{security.py, scheduler.py, workflow.py, leads.py, router.py}`

Automations turn manual AI flows into reliable, deduplicated background pipelines.

### Security, scheduling & DAG engine
- **Webhook authentication (`security.py`)**: Validates `X-Webhook-Signature` (`sha256=<hex>` or raw `<hex>`) using constant-time `hmac.compare_digest` over the raw request body. Fails closed if the header or secret is missing. Secrets resolve from the automation record or env vars (`AUTOMATION_WEBHOOK_SECRET`), never hardcoded, and are redacted from HTTP responses.
- **Cron validator (`scheduler.py`)**: Pure-Python 5-field cron parser (`minute hour day month weekday`, plus `@hourly`, `@daily`, `@weekly`, `@monthly`, `@yearly`, ranges, lists, steps, and month/weekday names) powering validation and next-run previews without an external scheduler daemon.
- **DAG execution & retries (`workflow.py`)**: Supports trigger kinds `webhook`, `cron`, `email`, and `form` (mapped onto `TriggerType`). Validates step dependencies and rejects cycles. Each step retries up to `max_retries` with exponential backoff metadata (`retry_history`, `retry_count`); downstream steps are skipped if a dependency fails.
- **Idempotency guarantee**: `automation_runs.idempotency_key` has a `UNIQUE` constraint in Postgres (and an identical check in `InMemoryDatabase`). Replaying the same webhook key raises `DuplicateRecordError`, returning the existing run with HTTP header `X-Idempotency-Replayed: true` instead of double-executing.

### Built-in template: Lead Research & HITL Outreach (`leads.py`)
1. Trigger fires with inbound lead details (name, email, company, role, source, notes).
2. Enriches company context (`CompanyResearchSummary`) via `generate_structured()` or deterministic fallback.
3. Scores the lead (`0–100`) and classifies tier (`hot` / `warm` / `cold`) using `LeadQualificationOutput` (or deterministic rubric over seniority keywords like CTO/VP/Director, free vs corporate email domain, intent source, and notes keywords like `enterprise`, `budget`, `poc`, `soc2`).
4. Persists the enriched record in `leads` scoped by `user_id`.
5. Drafts a personalized outreach email and **enqueues it as a `pending` row in `approvals`** rather than auto-sending externally—closing the loop with the HITL Approval Console (`/approvals`).

```mermaid
flowchart LR
    Trig["Webhook / Cron / Form\n(HMAC-SHA256 verified)"] --> Idem{"idempotency_key\nalready exists?"}
    Idem -- "Yes" --> Replay["Return existing run\nX-Idempotency-Replayed: true"]
    Idem -- "No" --> DAG["DAG Step Runner\n(cycle-checked, exp backoff)"]
    DAG --> Res["Step 1: Research Company\n(CompanyResearchSummary)"]
    Res --> Score["Step 2: Score Lead 0-100\n(hot / warm / cold)"]
    Score --> SaveL[("leads table\n(user_id isolated)")]
    Score --> Draft["Step 3: Draft Outreach Email"]
    Draft --> HITL[("approvals table\nstatus='pending'\n(never auto-sent!)")]
```
