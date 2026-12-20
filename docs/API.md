# AgentForge API Contract & Stage 1 Ownership

All backend contracts are defined in [`backend/app/core/schemas.py`](../backend/app/core/schemas.py) and mirrored in [`frontend/src/types/api.ts`](../frontend/src/types/api.ts). Every authenticated endpoint requires `Authorization: Bearer <supabase_jwt>` resolved via `Depends(get_current_user)` (returns `401` unless `APP_ENV=development` and `DEV_AUTH_BYPASS=true`).

## Standard Error Format (`ApiError`)

```json
{
  "code": "unauthorized",
  "message": "Authentication required. Provide a Bearer token.",
  "details": {}
}
```

## SSE Event Envelope (`SSEEvent`)

Streaming endpoints emit `Content-Type: text/event-stream` frames:

```
event: step
id: 1
data: {"step_index":0,"thought":"Searching documents","is_final":false}

```

Allowed `event` names: `step`, `tool_call`, `token`, `approval_required`, `done`, `error`.

---

## Core Endpoint (Stage 0)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `GET` | `/health` | Public | — | `HealthResponse` |

---

## Stage 1 Domain Endpoints

### 1. RAG (`/api/rag`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `POST` | `/api/rag/documents` | User | `multipart/form-data` (`file`) | `DocumentResponse` |
| `GET` | `/api/rag/documents` | User | query: `limit`, `offset` | `PaginatedResponse[DocumentResponse]` |
| `GET` | `/api/rag/documents/{document_id}` | User | — | `DocumentResponse` |
| `DELETE` | `/api/rag/documents/{document_id}` | User | — | `204 No Content` |
| `POST` | `/api/rag/query` | User | `RAGQueryRequest` | `RAGQueryResponse` |
| `GET` | `/api/rag/documents/{document_id}/chunks` | User | query: `limit`, `offset` | `PaginatedResponse[DocumentChunk]` |

### 2. ReAct Agents & Tools (`/api/agents`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `GET` | `/api/agents/tools` | User | — | `list[ToolDefinition]` |
| `POST` | `/api/agents/run` | User | `AgentRunRequest` (`stream=false`) | `AgentRunResponse` |
| `POST` | `/api/agents/stream` | User | `AgentRunRequest` (`stream=true`) | `text/event-stream` (`SSEEvent`) |
| `POST` | `/api/agents/resume/{approval_id}` | User | `ApprovalActionRequest` | `AgentRunResponse` |

### 3. Router & Cost (`/api/router`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `POST` | `/api/router/route` | User | `{ "prompt": string, "preferred_tier"?: ModelTier }` | `RouteDecision` |
| `GET` | `/api/router/costs` | User | query: `limit`, `offset` | `PaginatedResponse[CostEntry]` |
| `GET` | `/api/router/costs/summary` | User | query: `days` | `CostSummary` |
| `GET` | `/api/router/providers/health` | User | — | `list[ProviderHealth]` |

### 4. Observability (`/api/observability`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `GET` | `/api/observability/traces` | User | `TraceFilter` query params | `PaginatedResponse[TraceRecord]` |
| `GET` | `/api/observability/traces/{trace_id}` | User | — | `TraceRecord` |
| `POST` | `/api/observability/traces` | User | `TraceRecord` | `TraceRecord` |
| `GET` | `/api/observability/summary` | User | query: `session_id`, `model_tier` | `TraceSummary` |

### 5. Memory & HITL Approvals (`/api/memory`, `/api/approvals`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `GET` | `/api/memory/conversations` | User | query: `limit`, `offset` | `PaginatedResponse[ConversationRecord]` |
| `POST` | `/api/memory/conversations` | User | `{ "title"?: string, "model_tier"?: ModelTier }` | `ConversationRecord` |
| `GET` | `/api/memory/conversations/{conversation_id}` | User | — | `ConversationRecord` |
| `DELETE` | `/api/memory/conversations/{conversation_id}` | User | — | `204 No Content` |
| `POST` | `/api/memory/items` | User | `MemoryCreateRequest` | `MemoryItem` |
| `POST` | `/api/memory/search` | User | `MemoryQueryRequest` | `MemoryQueryResponse` |
| `DELETE` | `/api/memory/items/{memory_id}` | User | — | `204 No Content` |
| `GET` | `/api/approvals` | User | query: `status`, `limit`, `offset` | `PaginatedResponse[ApprovalRecord]` |
| `GET` | `/api/approvals/{approval_id}` | User | — | `ApprovalRecord` |
| `POST` | `/api/approvals/{approval_id}/action` | User | `ApprovalActionRequest` | `ApprovalRecord` |

### 6. Evals & Multi-Agent Debate (`/api/evals`, `/api/debate`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `GET` | `/api/evals/datasets` | User | — | `list[EvalDataset]` |
| `POST` | `/api/evals/run` | User | `EvalRunRequest` | `EvalRunResponse` |
| `GET` | `/api/evals/runs` | User | query: `dataset_name`, `limit`, `offset` | `PaginatedResponse[EvalRunResponse]` |
| `GET` | `/api/evals/runs/{run_id}` | User | — | `EvalRunResponse` |
| `GET` | `/api/evals/trends` | User | query: `dataset_name`, `limit` | `list[EvalTrendPoint]` |
| `POST` | `/api/debate/run` | User | `DebateRequest` | `DebateResponse` |

### 7. Automations & Leads (`/api/automations`, `/api/leads`)

| Method | Path | Auth | Request | Response |
|--------|------|------|---------|----------|
| `POST` | `/api/automations` | User | `AutomationCreateRequest` | `AutomationRecord` |
| `GET` | `/api/automations` | User | query: `is_active`, `limit`, `offset` | `PaginatedResponse[AutomationRecord]` |
| `GET` | `/api/automations/{automation_id}` | User | — | `AutomationRecord` |
| `DELETE` | `/api/automations/{automation_id}` | User | — | `204 No Content` |
| `POST` | `/api/automations/{automation_id}/trigger` | User | `WebhookPayload` | `AutomationRunRecord` |
| `POST` | `/api/automations/webhook/{automation_id}` | Secret / User | `WebhookPayload` | `AutomationRunRecord` |
| `GET` | `/api/automations/{automation_id}/runs` | User | query: `limit`, `offset` | `PaginatedResponse[AutomationRunRecord]` |
| `POST` | `/api/leads` | User | `LeadRecord` (server fills `id`, `user_id`) | `LeadRecord` |
| `GET` | `/api/leads` | User | query: `status`, `limit`, `offset` | `PaginatedResponse[LeadRecord]` |
| `POST` | `/api/leads/{lead_id}/score` | User | — | `LeadScoreResult` |

---

## Stage 1 Folder Ownership

Stage 1 agents MUST only create/edit files inside their assigned paths below. Do not modify `app/core/*`, `app/llm/*`, `app/main.py`, `frontend/src/App.tsx`, `frontend/src/types/api.ts`, or `supabase/migrations/001_initial_schema.sql` — the Stage 2 Integrator wires all routers and page routes.

| Domain | Backend Package | Backend Tests | Frontend Files | Route |
|--------|----------------|---------------|----------------|-------|
| **RAG** | `backend/app/rag/` | `backend/tests/rag/` | `frontend/src/pages/DocumentsPage.tsx` (+ `components/rag/*`) | `/documents` |
| **ReAct** | `backend/app/react/` | `backend/tests/react/` | `frontend/src/pages/ChatPage.tsx` (+ `components/chat/*`) | `/chat` |
| **Router + Cost** | `backend/app/router/` | `backend/tests/router/` | `frontend/src/pages/CostPage.tsx` (+ `components/cost/*`) | `/cost` |
| **Observability** | `backend/app/observability/` | `backend/tests/observability/` | `frontend/src/pages/TracesPage.tsx` (+ `components/traces/*`) | `/traces` |
| **Memory + HITL** | `backend/app/memory/` | `backend/tests/memory/` | `frontend/src/pages/ApprovalsPage.tsx` (+ `components/approvals/*`) | `/approvals` |
| **Eval + Debate** | `backend/app/evals/` | `backend/tests/evals/` | `frontend/src/pages/EvalsPage.tsx`, `frontend/src/pages/DebatePage.tsx` | `/evals`, `/debate` |
| **Automation** | `backend/app/automations/` | `backend/tests/automations/` | `frontend/src/pages/AutomationsPage.tsx` (+ `components/automations/*`) | `/automations` |
| **Integrator (Stage 2)** | `backend/app/main.py` (`register_routers`) | E2E tests | `frontend/src/App.tsx` | All |

Every Stage 1 backend package should expose `router: APIRouter` from its `router.py` (or `__init__.py`) so the Integrator can mount it cleanly inside `register_routers(app)`.
