#!/usr/bin/env python3
"""Seed realistic demo data for AgentForge across all 11 database tables.

Works transparently with BOTH:
  - `InMemoryDatabase` (local dev / `--dry-run` with zero external keys)
  - `SupabaseDatabase` (when `SUPABASE_URL` + key are configured in `.env`)

Uses deterministic UUIDv5 identifiers so repeated runs are safely idempotent.

Usage (from the `agentforge/` repo root):
    backend\\.venv\\Scripts\\python scripts/seed.py --dry-run
    backend\\.venv\\Scripts\\python scripts/seed.py
    backend\\.venv\\Scripts\\python scripts/seed.py --user-id <supabase-auth-uuid>
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_DNS, uuid5

# Ensure `backend/app` is importable whether invoked from repo root or scripts/
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
SAMPLE_DOCS_DIR = Path(__file__).resolve().parent / "sample_docs"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.database import (  # noqa: E402
    DatabaseBackend,
    DatabaseError,
    DuplicateRecordError,
    InMemoryDatabase,
    get_db,
)
from app.core.schemas import (  # noqa: E402
    ApprovalRecord,
    ApprovalStatus,
    AutomationRecord,
    AutomationRunRecord,
    ConversationMessage,
    ConversationRecord,
    EvalCaseResult,
    EvalRunResponse,
    EvalScores,
    LeadRecord,
    ModelTier,
    SpanRecord,
    ToolCallRecord,
    TraceRecord,
    TriggerType,
    WorkflowStep,
)
from app.memory.embeddings import embed_text as embed_memory_text  # noqa: E402
from app.rag.embeddings import embed_texts as embed_chunk_texts  # noqa: E402
from app.rag.ingestion import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    parse_document_pages,
    validate_upload,
)
from app.rag.security import scan_text  # noqa: E402

SAMPLE_DOC_FILES = (
    "agentforge_architecture_guide.md",
    "acme_cloud_security_policy.txt",
    "q4_sales_playbook.pdf",
)


def _det_id(user_id: str, key: str) -> str:
    """Generate a deterministic UUID string scoped to user_id and logical key."""
    return str(uuid5(NAMESPACE_DNS, f"agentforge.seed.{user_id}.{key}"))


def _ago(**kwargs: Any) -> datetime:
    return datetime.now(timezone.utc) - timedelta(**kwargs)


async def _safe_insert(
    db: DatabaseBackend,
    table: str,
    user_id: str,
    record: dict[str, Any],
    stats: dict[str, int],
) -> bool:
    """Insert a record idempotently, counting skips on duplicate keys."""
    try:
        await db.insert(table, user_id, record)
        stats[f"{table}:inserted"] = stats.get(f"{table}:inserted", 0) + 1
        return True
    except DuplicateRecordError:
        stats[f"{table}:skipped"] = stats.get(f"{table}:skipped", 0) + 1
        return False


def _build_traces(user_id: str) -> list[dict[str, Any]]:
    """Create 6 realistic observability traces across small/mid/large tiers."""
    t1_start = _ago(hours=6, minutes=10)
    t2_start = _ago(hours=4, minutes=40)
    t3_start = _ago(hours=3, minutes=15)
    t4_start = _ago(hours=2, minutes=5)
    t5_start = _ago(hours=1, minutes=20)
    t6_start = _ago(minutes=25)

    traces = [
        TraceRecord(
            id=_det_id(user_id, "trace.rag_security"),
            user_id=user_id,
            name="rag.query.security_policy",
            session_id="demo-session-rag",
            input_summary="What is the SEV-1 incident acknowledgment SLA and secret rotation interval?",
            output_summary="SEV-1 requires 15-minute acknowledgment and 1-hour containment; secrets rotate every 90 days.",
            status="ok",
            model_tier=ModelTier.SMALL,
            provider="groq",
            model="llama-3.1-8b-instant",
            prompt_tokens=640,
            completion_tokens=118,
            total_tokens=758,
            cost_usd=0.000042,
            latency_ms=412.5,
            created_at=t1_start,
            updated_at=t1_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t1.route"),
                    name="router.classify",
                    span_type="router",
                    start_time=t1_start,
                    end_time=t1_start + timedelta(milliseconds=18),
                    latency_ms=18.0,
                    input_data={"prompt_len": 78},
                    output_data={"difficulty": "simple", "tier": "small"},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t1.retrieve"),
                    name="rag.hybrid_search_rrf",
                    span_type="retrieval",
                    start_time=t1_start + timedelta(milliseconds=19),
                    end_time=t1_start + timedelta(milliseconds=104),
                    latency_ms=85.0,
                    input_data={"top_k": 5, "rrf_k": 60},
                    output_data={"hits": 5, "top_doc": "acme_cloud_security_policy.txt"},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t1.llm"),
                    name="llm.groq.synthesize",
                    span_type="llm",
                    start_time=t1_start + timedelta(milliseconds=105),
                    end_time=t1_start + timedelta(milliseconds=365),
                    latency_ms=260.0,
                    input_data={"model": "llama-3.1-8b-instant", "prompt_tokens": 640},
                    output_data={"completion_tokens": 118},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t1.guard"),
                    name="rag.grounding_check",
                    span_type="guardrail",
                    start_time=t1_start + timedelta(milliseconds=366),
                    end_time=t1_start + timedelta(milliseconds=412),
                    latency_ms=49.5,
                    input_data={"citation_count": 2},
                    output_data={"is_grounded": True, "confidence": 0.94},
                ),
            ],
            metadata={"source": "seed", "dataset": "demo"},
        ),
        TraceRecord(
            id=_det_id(user_id, "trace.react_discount"),
            user_id=user_id,
            name="react.agent.discount_check",
            session_id="demo-session-react",
            input_summary="Calculate annual price for 25-seat Growth plan with 18% discount and check approval rules.",
            output_summary="Annualized total is $18,686.16 (down from $22,788.00). Requires Regional Sales Director approval.",
            status="ok",
            model_tier=ModelTier.MID,
            provider="nvidia_nim",
            model="meta/llama-3.1-70b-instruct",
            prompt_tokens=1180,
            completion_tokens=245,
            total_tokens=1425,
            cost_usd=0.000512,
            latency_ms=1184.2,
            created_at=t2_start,
            updated_at=t2_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t2.route"),
                    name="router.classify",
                    span_type="router",
                    start_time=t2_start,
                    end_time=t2_start + timedelta(milliseconds=22),
                    latency_ms=22.0,
                    output_data={"difficulty": "moderate", "tier": "mid"},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t2.tool_calc"),
                    name="tool.calculator",
                    span_type="tool",
                    start_time=t2_start + timedelta(milliseconds=30),
                    end_time=t2_start + timedelta(milliseconds=38),
                    latency_ms=8.0,
                    input_data={"expression": "1899 * 12 * 0.82"},
                    output_data={"result": 18686.16},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t2.tool_rag"),
                    name="tool.search_docs",
                    span_type="retrieval",
                    start_time=t2_start + timedelta(milliseconds=40),
                    end_time=t2_start + timedelta(milliseconds=145),
                    latency_ms=105.0,
                    input_data={"query": "discount approval matrix 18%"},
                    output_data={"filename": "q4_sales_playbook.pdf", "page_number": 3},
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t2.llm"),
                    name="llm.nim.final_answer",
                    span_type="llm",
                    start_time=t2_start + timedelta(milliseconds=150),
                    end_time=t2_start + timedelta(milliseconds=1184),
                    latency_ms=1034.2,
                ),
            ],
            metadata={"source": "seed", "hitl_escalated": False},
        ),
        TraceRecord(
            id=_det_id(user_id, "trace.debate_architecture"),
            user_id=user_id,
            name="evals.debate.hybrid_vs_dense",
            session_id="demo-session-evals",
            input_summary="Debate: Hybrid RRF retrieval vs dense-only pgvector search for enterprise policy QA.",
            output_summary="Verdict: proponent (hybrid RRF) wins with 0.88 confidence due to exact acronym/SLA recall.",
            status="ok",
            model_tier=ModelTier.LARGE,
            provider="anthropic",
            model="claude-3-5-sonnet-latest",
            prompt_tokens=2340,
            completion_tokens=610,
            total_tokens=2950,
            cost_usd=0.016170,
            latency_ms=2640.8,
            created_at=t3_start,
            updated_at=t3_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t3.round1"),
                    name="debate.round_1",
                    span_type="llm",
                    start_time=t3_start,
                    end_time=t3_start + timedelta(milliseconds=1150),
                    latency_ms=1150.0,
                ),
                SpanRecord(
                    id=_det_id(user_id, "span.t3.judge"),
                    name="debate.judge_verdict",
                    span_type="llm",
                    start_time=t3_start + timedelta(milliseconds=1155),
                    end_time=t3_start + timedelta(milliseconds=2640),
                    latency_ms=1485.8,
                    output_data={"winner": "proponent", "confidence": 0.88},
                ),
            ],
            metadata={"source": "seed", "rounds": 2},
        ),
        TraceRecord(
            id=_det_id(user_id, "trace.provider_timeout"),
            user_id=user_id,
            name="llm.fallback.nim_timeout",
            session_id="demo-session-cost",
            input_summary="Synthesize multi-document compliance gap analysis across Q4 playbook and security policy.",
            output_summary="Upstream NIM request timed out after 45s; fallback routed to small tier.",
            status="error",
            model_tier=ModelTier.MID,
            provider="nvidia_nim",
            model="meta/llama-3.1-70b-instruct",
            prompt_tokens=1520,
            completion_tokens=0,
            total_tokens=1520,
            cost_usd=0.0,
            latency_ms=45012.0,
            created_at=t4_start,
            updated_at=t4_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t4.llm"),
                    name="llm.nim.generate",
                    span_type="llm",
                    status="error",
                    start_time=t4_start,
                    end_time=t4_start + timedelta(milliseconds=45012),
                    latency_ms=45012.0,
                    error="ReadTimeout: upstream provider exceeded LLM_TIMEOUT_SECONDS=45.0",
                ),
            ],
            metadata={"source": "seed", "fallback_triggered": True},
        ),
        TraceRecord(
            id=_det_id(user_id, "trace.automation_lead"),
            user_id=user_id,
            name="automation.inbound_lead_pipeline",
            session_id="demo-session-auto",
            input_summary="Webhook event lead.created for Priya Nair (VP Engineering, FinPulse).",
            output_summary="Lead scored 92/100 (hot); CRM summary prepared and notification queued.",
            status="ok",
            model_tier=ModelTier.SMALL,
            provider="groq",
            model="llama-3.1-8b-instant",
            prompt_tokens=410,
            completion_tokens=96,
            total_tokens=506,
            cost_usd=0.000028,
            latency_ms=332.4,
            created_at=t5_start,
            updated_at=t5_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t5.wf"),
                    name="workflow.score_lead",
                    span_type="workflow",
                    start_time=t5_start,
                    end_time=t5_start + timedelta(milliseconds=332),
                    latency_ms=332.4,
                    output_data={"score": 92, "tier": "hot"},
                ),
            ],
            metadata={"source": "seed", "idempotency_key": "evt-lead-finpulse-001"},
        ),
        TraceRecord(
            id=_det_id(user_id, "trace.hitl_paused"),
            user_id=user_id,
            name="react.agent.email_escalation",
            session_id="demo-session-hitl",
            input_summary="Draft and send a 22% enterprise discount quote email to VP Engineering at FinPulse.",
            output_summary="Paused at tool send_email pending HITL approval.",
            status="ok",
            model_tier=ModelTier.MID,
            provider="nvidia_nim",
            model="meta/llama-3.1-70b-instruct",
            prompt_tokens=890,
            completion_tokens=164,
            total_tokens=1054,
            cost_usd=0.000371,
            latency_ms=894.6,
            created_at=t6_start,
            updated_at=t6_start,
            spans=[
                SpanRecord(
                    id=_det_id(user_id, "span.t6.guard"),
                    name="hitl.approval_gate",
                    span_type="guardrail",
                    start_time=t6_start,
                    end_time=t6_start + timedelta(milliseconds=12),
                    latency_ms=12.0,
                    input_data={"tool_name": "send_email"},
                    output_data={"action": "paused_for_approval"},
                ),
            ],
            metadata={"source": "seed", "paused": True},
        ),
    ]
    return [t.model_dump(mode="json") for t in traces]


async def _ensure_supabase_auth_user(user_id: str, user_email: str) -> None:
    """Create the seed user in Supabase `auth.users` via Admin API if missing."""
    settings = get_settings()
    if not (settings.SUPABASE_URL and settings.SUPABASE_SERVICE_ROLE_KEY):
        return
    import httpx

    headers = {
        "apikey": settings.SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {settings.SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{settings.SUPABASE_URL}/auth/v1/admin/users/{user_id}",
            headers=headers,
        )
        if resp.status_code == 200:
            return
        create_resp = await client.post(
            f"{settings.SUPABASE_URL}/auth/v1/admin/users",
            headers=headers,
            json={
                "id": user_id,
                "email": user_email,
                "email_confirm": True,
                "user_metadata": {"display_name": "AgentForge Demo Admin"},
            },
        )
        if create_resp.status_code not in (200, 201, 409, 422):
            raise DatabaseError(
                f"Failed to ensure Supabase auth.users record ({create_resp.status_code}): {create_resp.text}"
            )


async def seed_all(
    *,
    db: DatabaseBackend,
    user_id: str,
    user_email: str,
) -> dict[str, Any]:
    """Seed all AgentForge tables for `user_id` and return a structured summary."""
    stats: dict[str, int] = {}
    doc_summaries: list[dict[str, Any]] = []
    embedding_dims: set[int] = set()

    if db.name == "supabase":
        await _ensure_supabase_auth_user(user_id, user_email)

    # 1. User profile
    await _safe_insert(
        db,
        "users",
        user_id,
        {
            "id": user_id,
            "email": user_email,
            "display_name": "AgentForge Demo Admin",
            "role": "admin",
            "metadata": {"seeded": True, "workspace": "demo"},
        },
        stats,
    )

    # 2. Documents + Chunks (parsed through real Stage 1 RAG pipeline helpers)
    for filename in SAMPLE_DOC_FILES:
        file_path = SAMPLE_DOCS_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing sample document: {file_path}")

        raw_bytes = file_path.read_bytes()
        safe_name, ext, mime_type = validate_upload(filename=filename, content=raw_bytes)
        pages = parse_document_pages(raw_bytes, ext)
        drafts = chunk_pages(
            pages,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
        embeddings = await embed_chunk_texts([draft.content for draft in drafts])
        for vec in embeddings:
            embedding_dims.add(len(vec))

        page_count = max(page.page_number for page in pages)
        doc_id = _det_id(user_id, f"document.{safe_name}")
        flagged_chunks = 0
        categories: set[str] = set()

        chunk_payloads: list[dict[str, Any]] = []
        for draft, embedding in zip(drafts, embeddings):
            scan = scan_text(draft.content)
            if scan.is_flagged:
                flagged_chunks += 1
                categories.update(scan.categories)
            chunk_payloads.append(
                {
                    "id": _det_id(user_id, f"chunk.{safe_name}.{draft.chunk_index}"),
                    "document_id": doc_id,
                    "chunk_index": draft.chunk_index,
                    "page_number": draft.page_number,
                    "content": draft.content,
                    "embedding": embedding,
                    "metadata": {
                        "filename": safe_name,
                        "char_start": draft.char_start,
                        "char_end": draft.char_end,
                        "injection_flagged": scan.is_flagged,
                        "injection_risk_score": scan.risk_score,
                        "injection_findings": scan.findings,
                    },
                }
            )

        doc_inserted = await _safe_insert(
            db,
            "documents",
            user_id,
            {
                "id": doc_id,
                "filename": safe_name,
                "mime_type": mime_type,
                "file_size": len(raw_bytes),
                "page_count": page_count,
                "status": "ready",
                "metadata": {
                    "extension": ext,
                    "chunk_size": DEFAULT_CHUNK_SIZE,
                    "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
                    "chunk_count": len(chunk_payloads),
                    "injection_flagged": flagged_chunks > 0,
                    "flagged_chunk_count": flagged_chunks,
                    "injection_categories": sorted(categories),
                    "seeded": True,
                },
            },
            stats,
        )
        if doc_inserted:
            for chunk_record in chunk_payloads:
                await _safe_insert(db, "chunks", user_id, chunk_record, stats)

        doc_summaries.append(
            {
                "filename": safe_name,
                "mime_type": mime_type,
                "bytes": len(raw_bytes),
                "pages": page_count,
                "chunks": len(chunk_payloads),
                "flagged_chunks": flagged_chunks,
                "status": "inserted" if doc_inserted else "skipped",
            }
        )

    # 3. Conversations
    conv_rag_id = _det_id(user_id, "conversation.security_qa")
    conv_react_id = _det_id(user_id, "conversation.discount_review")
    conversations = [
        ConversationRecord(
            id=conv_rag_id,
            user_id=user_id,
            title="Security Policy & RLS Audit",
            model_tier=ModelTier.SMALL,
            created_at=_ago(hours=6, minutes=12),
            updated_at=_ago(hours=6, minutes=10),
            messages=[
                ConversationMessage(
                    id=_det_id(user_id, "msg.c1.1"),
                    role="user",
                    content="What are our webhook authentication rules and SEV-1 incident response SLAs?",
                    created_at=_ago(hours=6, minutes=12),
                ),
                ConversationMessage(
                    id=_det_id(user_id, "msg.c1.2"),
                    role="assistant",
                    content=(
                        "Per acme_cloud_security_policy.txt (SEC-2026-04), incoming webhooks must verify "
                        "HMAC-SHA256 via the X-Webhook-Signature header in constant time and fail closed "
                        "on invalid signatures. SEV-1 incidents require acknowledgment in 15 minutes, "
                        "containment within 1 hour, and stakeholder notification within 24 hours."
                    ),
                    created_at=_ago(hours=6, minutes=10),
                ),
            ],
            metadata={"source": "seed"},
        ),
        ConversationRecord(
            id=conv_react_id,
            user_id=user_id,
            title="FinPulse Enterprise Deal Review",
            model_tier=ModelTier.MID,
            created_at=_ago(hours=4, minutes=42),
            updated_at=_ago(hours=4, minutes=40),
            messages=[
                ConversationMessage(
                    id=_det_id(user_id, "msg.c2.1"),
                    role="user",
                    content="Compute an annual quote for the Growth plan at an 18% discount and verify approval rules.",
                    created_at=_ago(hours=4, minutes=42),
                ),
                ConversationMessage(
                    id=_det_id(user_id, "msg.c2.2"),
                    role="assistant",
                    content=(
                        "Growth list price is $1,899/month ($22,788/year). With an 18% discount, the annual "
                        "quote is $18,686.16. According to q4_sales_playbook.pdf (page 3), discounts between "
                        "11% and 20% require written Regional Sales Director approval."
                    ),
                    tool_calls=[
                        ToolCallRecord(
                            id=_det_id(user_id, "tc.c2.calc"),
                            tool_name="calculator",
                            arguments={"expression": "1899 * 12 * 0.82"},
                            output={"result": 18686.16},
                            latency_ms=8.0,
                        )
                    ],
                    created_at=_ago(hours=4, minutes=40),
                ),
            ],
            metadata={"source": "seed"},
        ),
    ]
    for conv in conversations:
        await _safe_insert(db, "conversations", user_id, conv.model_dump(mode="json"), stats)

    # 4. Memories (with real 384-dim embeddings)
    memory_specs = [
        ("mem.1", conv_rag_id, "long", 0.92, "User prefers concise, citation-backed answers referencing exact filenames and page numbers."),
        ("mem.2", conv_rag_id, "long", 0.95, "All production deployments must keep DEV_AUTH_BYPASS=false and enforce Supabase RLS via auth.uid()."),
        ("mem.3", conv_react_id, "summary", 0.86, "FinPulse (VP Eng Priya Nair) requested a 22% Enterprise discount quote; requires VP of Sales + Finance approval."),
        ("mem.4", conv_react_id, "short", 0.72, "Current Q4 net-new ARR target is $4.2M with 3.5x pipeline coverage."),
        ("mem.5", None, "long", 0.88, "Route simple lookups to Groq (small), moderate synthesis to NVIDIA NIM (mid), and complex debates to Claude (large)."),
    ]
    for key, conv_id, mem_type, importance, content in memory_specs:
        vec = embed_memory_text(content)
        embedding_dims.add(len(vec))
        await _safe_insert(
            db,
            "memories",
            user_id,
            {
                "id": _det_id(user_id, key),
                "conversation_id": conv_id,
                "memory_type": mem_type,
                "content": content,
                "embedding": vec,
                "importance": importance,
                "metadata": {"source": "seed"},
            },
            stats,
        )

    # 5. HITL Approvals (1 pending for interactive demo + 1 approved history item)
    approvals = [
        ApprovalRecord(
            id=_det_id(user_id, "approval.pending_discount_email"),
            user_id=user_id,
            conversation_id=conv_react_id,
            tool_name="send_email",
            tool_args={
                "to": "priya.nair@finpulse.example",
                "subject": "Acme Cloud Enterprise Quote (22% Discount Requested)",
                "body": (
                    "Hi Priya,\n\nAttached is our proposed Enterprise plan ($5,070/mo on annual prepay, "
                    "reflecting a 22% discount subject to Deal Desk sign-off). Let's confirm your security review date.\n\nBest,\nAcme Cloud Team"
                ),
            },
            reason="Discount exceeds 20% threshold (q4_sales_playbook.pdf p.3) and action sends an external email.",
            status=ApprovalStatus.PENDING,
            paused_state={
                "run_id": _det_id(user_id, "run.paused_email"),
                "step_index": 2,
                "model_tier": "mid",
                "original_prompt": "Draft and send a 22% enterprise discount quote email to VP Engineering at FinPulse.",
                "pending_tool": "send_email",
                "prior_observations": [
                    "Verified FinPulse is scored 92/100 (hot) with enterprise domain.",
                    "Playbook page 3 requires VP of Sales and Finance Deal Desk approval for 21-30% discounts.",
                ],
            },
            created_at=_ago(minutes=25),
            updated_at=_ago(minutes=25),
        ),
        ApprovalRecord(
            id=_det_id(user_id, "approval.approved_crm_update"),
            user_id=user_id,
            conversation_id=conv_react_id,
            tool_name="update_lead_status",
            tool_args={"lead_email": "marcus.chen@northstarai.example", "status": "qualified", "tier": "hot"},
            reason="High-confidence inbound lead escalation to Account Executive queue.",
            status=ApprovalStatus.APPROVED,
            paused_state={"step_index": 1, "original_prompt": "Qualify Northstar AI lead and notify AE."},
            reviewer_note="Confirmed B2B domain and budget window in discovery call notes.",
            resolved_at=_ago(hours=3, minutes=50),
            created_at=_ago(hours=4),
            updated_at=_ago(hours=3, minutes=50),
        ),
    ]
    for approval in approvals:
        await _safe_insert(db, "approvals", user_id, approval.model_dump(mode="json"), stats)

    # 6. Observability Traces with nested spans
    for trace in _build_traces(user_id):
        await _safe_insert(db, "traces", user_id, trace, stats)

    # 7. Eval Runs (improving trend across 3 historical runs)
    eval_runs = [
        EvalRunResponse(
            id=_det_id(user_id, "eval.run.1"),
            user_id=user_id,
            dataset_name="rag_grounding",
            model_tier=ModelTier.SMALL,
            status="completed",
            case_count=3,
            scores=EvalScores(correctness=0.74, groundedness=0.78, relevance=0.81, overall=0.78),
            results=[
                EvalCaseResult(
                    case_id="rg-1",
                    input="What is the SEV-1 acknowledgment SLA?",
                    expected_output="15 minutes",
                    actual_output="SEV-1 alerts must be acknowledged within 15 minutes.",
                    scores=EvalScores(correctness=0.92, groundedness=0.95, relevance=0.94, overall=0.94),
                    rationale="Exact match to security policy section 5.",
                    passed=True,
                    latency_ms=390.0,
                ),
            ],
            summary={"pass_rate": 0.67, "baseline": "initial_chunking"},
            created_at=_ago(days=4),
        ),
        EvalRunResponse(
            id=_det_id(user_id, "eval.run.2"),
            user_id=user_id,
            dataset_name="rag_grounding",
            model_tier=ModelTier.MID,
            status="completed",
            case_count=3,
            scores=EvalScores(correctness=0.86, groundedness=0.89, relevance=0.88, overall=0.88),
            results=[
                EvalCaseResult(
                    case_id="rg-1",
                    input="What is the discount approval rule for 25%?",
                    expected_output="VP of Sales and Finance Deal Desk approval",
                    actual_output="Discounts between 21% and 30% require VP of Sales and Finance Deal Desk sign-off.",
                    scores=EvalScores(correctness=0.95, groundedness=0.94, relevance=0.92, overall=0.94),
                    rationale="Accurately cites page 3 matrix.",
                    passed=True,
                    latency_ms=610.0,
                ),
            ],
            summary={"pass_rate": 1.0, "change": "enabled_rrf_rerank"},
            created_at=_ago(days=2),
        ),
        EvalRunResponse(
            id=_det_id(user_id, "eval.run.3"),
            user_id=user_id,
            dataset_name="agentforge_core",
            model_tier=ModelTier.MID,
            status="completed",
            case_count=4,
            scores=EvalScores(correctness=0.91, groundedness=0.92, relevance=0.93, overall=0.92),
            results=[
                EvalCaseResult(
                    case_id="core-1",
                    input="How are duplicate webhook deliveries prevented?",
                    expected_output="Unique idempotency_key constraint in automation_runs",
                    actual_output="AgentForge enforces a UNIQUE constraint on automation_runs.idempotency_key.",
                    scores=EvalScores(correctness=0.96, groundedness=0.93, relevance=0.95, overall=0.95),
                    rationale="Concise and technically exact.",
                    passed=True,
                    latency_ms=540.0,
                ),
            ],
            summary={"pass_rate": 1.0, "change": "structured_retry_feedback"},
            created_at=_ago(hours=5),
        ),
    ]
    for er in eval_runs:
        payload = er.model_dump(mode="json")
        payload.setdefault("updated_at", payload["created_at"])
        await _safe_insert(db, "eval_runs", user_id, payload, stats)

    # 8. Automations + Runs (zero hardcoded webhook secrets; references env var name)
    auto_lead_id = _det_id(user_id, "automation.inbound_leads")
    auto_digest_id = _det_id(user_id, "automation.rag_digest")
    automations = [
        AutomationRecord(
            id=auto_lead_id,
            user_id=user_id,
            name="Inbound Lead Qualification",
            description="Validates HMAC-signed lead webhooks, scores leads with AI, and queues AE notifications for hot prospects.",
            trigger_type=TriggerType.WEBHOOK,
            trigger_config={"secret_env": "AUTOMATION_WEBHOOK_SECRET", "event": "lead.created"},
            steps=[
                WorkflowStep(
                    id=_det_id(user_id, "step.lead.score"),
                    name="Score Inbound Lead",
                    action_type="score_lead",
                    config={"auto_qualify_threshold": 75},
                    max_retries=2,
                ),
                WorkflowStep(
                    id=_det_id(user_id, "step.lead.notify"),
                    name="Notify Account Executive",
                    action_type="notify",
                    config={"channel": "sales-hot-leads"},
                    max_retries=2,
                ),
            ],
            is_active=True,
            webhook_secret=None,
            created_at=_ago(days=3),
            updated_at=_ago(hours=2),
        ),
        AutomationRecord(
            id=auto_digest_id,
            user_id=user_id,
            name="Daily RAG Health Digest",
            description="Summarizes document ingestion flags, trace error rates, and eval regressions each morning.",
            trigger_type=TriggerType.SCHEDULE,
            trigger_config={"cron": "0 8 * * *", "timezone": "UTC"},
            steps=[
                WorkflowStep(
                    id=_det_id(user_id, "step.digest.llm"),
                    name="Generate Health Summary",
                    action_type="llm",
                    config={"tier": "small", "prompt": "Summarize today's trace errors and grounding score trends."},
                    max_retries=1,
                ),
                WorkflowStep(
                    id=_det_id(user_id, "step.digest.notify"),
                    name="Post Digest",
                    action_type="notify",
                    config={"channel": "ai-ops-alerts"},
                    max_retries=2,
                ),
            ],
            is_active=True,
            webhook_secret=None,
            created_at=_ago(days=5),
            updated_at=_ago(hours=10),
        ),
    ]
    for auto in automations:
        await _safe_insert(db, "automations", user_id, auto.model_dump(mode="json"), stats)

    auto_runs = [
        AutomationRunRecord(
            id=_det_id(user_id, "autorun.1"),
            user_id=user_id,
            automation_id=auto_lead_id,
            idempotency_key=f"seed-{user_id[:8]}-lead-finpulse-001",
            status="succeeded",
            retry_count=0,
            max_retries=3,
            trigger_payload={"event": "lead.created", "email": "priya.nair@finpulse.example"},
            step_outputs=[
                {"step": "Score Inbound Lead", "status": "ok", "score": 92, "tier": "hot"},
                {"step": "Notify Account Executive", "status": "ok", "channel": "sales-hot-leads"},
            ],
            started_at=_ago(hours=1, minutes=20),
            completed_at=_ago(hours=1, minutes=19),
            created_at=_ago(hours=1, minutes=20),
            updated_at=_ago(hours=1, minutes=19),
        ),
        AutomationRunRecord(
            id=_det_id(user_id, "autorun.2"),
            user_id=user_id,
            automation_id=auto_lead_id,
            idempotency_key=f"seed-{user_id[:8]}-lead-retry-002",
            status="failed",
            retry_count=2,
            max_retries=3,
            trigger_payload={"event": "lead.created", "email": "ops@cloudyops.example"},
            step_outputs=[{"step": "Score Inbound Lead", "status": "ok", "score": 68, "tier": "warm"}],
            error="Transient notification webhook timeout after 2 retries.",
            started_at=_ago(hours=8),
            completed_at=_ago(hours=7, minutes=58),
            created_at=_ago(hours=8),
            updated_at=_ago(hours=7, minutes=58),
        ),
        AutomationRunRecord(
            id=_det_id(user_id, "autorun.3"),
            user_id=user_id,
            automation_id=auto_digest_id,
            idempotency_key=f"seed-{user_id[:8]}-digest-2026-12-20",
            status="succeeded",
            retry_count=0,
            max_retries=3,
            trigger_payload={"event": "schedule.tick", "cron": "0 8 * * *"},
            step_outputs=[
                {"step": "Generate Health Summary", "status": "ok", "summary": "5/6 traces healthy; eval overall 0.92."},
                {"step": "Post Digest", "status": "ok", "channel": "ai-ops-alerts"},
            ],
            started_at=_ago(hours=10),
            completed_at=_ago(hours=9, minutes=59),
            created_at=_ago(hours=10),
            updated_at=_ago(hours=9, minutes=59),
        ),
    ]
    for run in auto_runs:
        await _safe_insert(db, "automation_runs", user_id, run.model_dump(mode="json"), stats)

    # 9. Leads (hot / warm / cold across full lifecycle)
    leads = [
        LeadRecord(
            id=_det_id(user_id, "lead.1"),
            user_id=user_id,
            name="Priya Nair",
            email="priya.nair@finpulse.example",
            company="FinPulse Financial",
            role="VP of Engineering",
            source="webhook",
            notes="Needs SOC 2 compliant RAG with HITL approvals and LLM cost routing within 45 days.",
            status="qualified",
            score=92.0,
            tier="hot",
            score_reasons=["VP-level buyer", "SOC 2 / security urgency", "45-day timeline", "Enterprise domain"],
            created_at=_ago(hours=2),
            updated_at=_ago(hours=1, minutes=20),
        ),
        LeadRecord(
            id=_det_id(user_id, "lead.2"),
            user_id=user_id,
            name="Marcus Chen",
            email="marcus.chen@northstarai.example",
            company="Northstar AI",
            role="Head of Platform",
            source="webhook",
            notes="Evaluating multi-provider fallback across Groq, NIM, and Claude for 120 engineers.",
            status="contacted",
            score=84.0,
            tier="hot",
            score_reasons=["Decision-maker title", "Multi-provider pain point", "120-person engineering org"],
            created_at=_ago(days=1),
            updated_at=_ago(hours=3, minutes=50),
        ),
        LeadRecord(
            id=_det_id(user_id, "lead.3"),
            user_id=user_id,
            name="Elena Alvarez",
            email="elena@medbridge.example",
            company="MedBridge Health",
            role="Director of Data Science",
            source="form",
            notes="Interested in eval regression tracking and citation grounding for clinical ops docs.",
            status="new",
            score=78.0,
            tier="hot",
            score_reasons=["Director+ role", "High-value regulated vertical", "Explicit eval & grounding need"],
            created_at=_ago(days=1, hours=6),
            updated_at=_ago(days=1, hours=6),
        ),
        LeadRecord(
            id=_det_id(user_id, "lead.4"),
            user_id=user_id,
            name="David Kowalski",
            email="dkowalski@cloudyops.example",
            company="CloudyOps",
            role="Staff ML Engineer",
            source="manual",
            notes="Benchmarking hybrid RRF retrieval and automation webhooks for Q1 roadmap.",
            status="new",
            score=62.0,
            tier="warm",
            score_reasons=["Strong technical champion", "Q1 timeline (3-6 months)"],
            created_at=_ago(days=2),
            updated_at=_ago(days=2),
        ),
        LeadRecord(
            id=_det_id(user_id, "lead.5"),
            user_id=user_id,
            name="Hannah Brooks",
            email="hbrooks@retailgrid.example",
            company="RetailGrid",
            role="Product Manager",
            source="form",
            notes="Exploring internal Q&A chatbot options; no budget approved yet.",
            status="converted",
            score=56.0,
            tier="warm",
            score_reasons=["Clear internal use case", "Budget pending next cycle"],
            created_at=_ago(days=4),
            updated_at=_ago(days=1, hours=12),
        ),
        LeadRecord(
            id=_det_id(user_id, "lead.6"),
            user_id=user_id,
            name="Jordan Patel",
            email="jordan.demo@gmail.com",
            company="",
            role="Student",
            source="manual",
            notes="Looking for general learning examples for a university seminar.",
            status="disqualified",
            score=22.0,
            tier="cold",
            score_reasons=["Personal email domain", "No commercial project scope"],
            created_at=_ago(days=5),
            updated_at=_ago(days=4),
        ),
    ]
    for lead in leads:
        await _safe_insert(db, "leads", user_id, lead.model_dump(mode="json"), stats)

    return {
        "backend": db.name,
        "user_id": user_id,
        "embedding_dims": sorted(embedding_dims),
        "sample_docs": doc_summaries,
        "stats": stats,
    }


def _print_summary(result: dict[str, Any], dry_run: bool) -> None:
    mode = "DRY-RUN (isolated InMemoryDatabase)" if dry_run else f"LIVE ({result['backend']})"
    print(f"=== AgentForge Seed Complete [{mode}] ===")
    print(f"Target user_id : {result['user_id']}")
    print(f"Embedding dims : {result['embedding_dims']}")
    print("\nSample documents parsed & chunked:")
    for doc in result["sample_docs"]:
        print(
            f"  - {doc['filename']} ({doc['mime_type']}, {doc['bytes']} B) -> "
            f"{doc['pages']} page(s), {doc['chunks']} chunk(s), "
            f"flagged={doc['flagged_chunks']} [{doc['status']}]"
        )
    print("\nTable counts:")
    for key in sorted(result["stats"]):
        print(f"  - {key}: {result['stats'][key]}")


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Seed AgentForge demo data across all domains.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate parsing, embeddings, schemas, and inserts in an isolated in-memory DB.",
    )
    parser.add_argument(
        "--user-id",
        default=settings.DEV_USER_ID,
        help="UUID of the target user (must exist in auth.users when seeding live Supabase).",
    )
    parser.add_argument(
        "--email",
        default=settings.DEV_USER_EMAIL,
        help="Email address for the seeded demo user profile.",
    )
    return parser.parse_args()


async def _main_async() -> int:
    args = parse_args()
    db: DatabaseBackend = InMemoryDatabase() if args.dry_run else get_db()
    try:
        result = await seed_all(db=db, user_id=args.user_id, user_email=args.email)
    except DatabaseError as exc:
        print(f"Seed failed against {db.name} backend: {exc}", file=sys.stderr)
        if db.name == "supabase":
            print(
                "Tip: Ensure migrations in supabase/migrations/001_initial_schema.sql are applied "
                "and --user-id matches an existing user in Supabase Authentication -> Users.",
                file=sys.stderr,
            )
        return 1
    _print_summary(result, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main_async()))
