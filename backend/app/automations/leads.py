"""Lead management, AI qualification scoring, and HITL outreach workflow.

Implements the built-in **Lead Research & HITL Outreach** automation pipeline:
1. New inbound lead payload arrives from webhook/form/manual trigger.
2. Research company context (LLM structured output when configured, with a
   deterministic enrichment fallback when running without live API keys).
3. Produce a structured qualification summary, numeric score (0-100), and tier
   (``hot`` / ``warm`` / ``cold``) via ``generate_structured()``.
4. Save the enriched lead record to the ``leads`` table scoped by ``user_id``.
5. Draft a personalized outreach email and enqueue it as a ``pending``
   Human-in-the-Loop (HITL) approval in the ``approvals`` table instead of
   auto-sending externally.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.database import DatabaseBackend
from app.core.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    AutomationCreateRequest,
    LeadRecord,
    LeadScoreResult,
    LLMMessage,
    ModelTier,
    TriggerType,
    WorkflowStep,
    new_id,
)
from app.llm import LLMClient, ProviderError, StructuredOutputError, generate_structured, get_llm_client

LEAD_WORKFLOW_TEMPLATE_ID = "lead-research-hitl-outreach"

_FREE_EMAIL_DOMAINS = frozenset(
    {
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "icloud.com",
        "aol.com",
        "protonmail.com",
        "proton.me",
        "mail.com",
        "gmx.com",
    }
)

_HIGH_INTENT_SOURCES = frozenset(
    {"demo", "enterprise", "referral", "pricing", "sales", "partner", "inbound", "form"}
)

_SENIOR_ROLE_KEYWORDS = (
    ("ceo", 26, "C-level executive decision maker"),
    ("cto", 26, "Technical executive decision maker"),
    ("coo", 25, "Operations executive decision maker"),
    ("cfo", 25, "Finance executive decision maker"),
    ("founder", 24, "Founder/owner with direct buying authority"),
    ("co-founder", 24, "Co-founder with direct buying authority"),
    ("vp", 22, "Vice President level stakeholder"),
    ("vice president", 22, "Vice President level stakeholder"),
    ("head of", 20, "Department head overseeing initiatives"),
    ("director", 18, "Director-level budget influencer"),
    ("principal", 14, "Senior principal technical champion"),
    ("lead", 12, "Team lead involved in evaluation"),
    ("manager", 10, "Manager evaluating team solutions"),
    ("engineer", 8, "Practitioner evaluating technical fit"),
)

_INTENT_NOTE_KEYWORDS = (
    ("enterprise", 12, "Enterprise deployment requirement mentioned"),
    ("budget", 10, "Active budget referenced in notes"),
    ("urgent", 10, "Urgent timeline indicated"),
    ("asap", 9, "Immediate evaluation requested"),
    ("q1", 6, "Specific quarterly target mentioned"),
    ("q2", 6, "Specific quarterly target mentioned"),
    ("q3", 6, "Specific quarterly target mentioned"),
    ("q4", 6, "Specific quarterly target mentioned"),
    ("pilot", 8, "Interested in running a pilot"),
    ("poc", 8, "Requested a proof of concept"),
    ("migration", 7, "Active platform migration underway"),
    ("soc2", 7, "Security/compliance readiness inquiry"),
    ("security", 5, "Security requirements highlighted"),
    ("api", 5, "Integration/API use case specified"),
    ("team", 4, "Multi-seat team rollout indicated"),
    ("automation", 5, "Clear workflow automation objective"),
    ("demo", 7, "Requested a live product demo"),
)


class CompanyResearchSummary(BaseModel):
    """Structured research brief synthesized for a lead's organization."""

    company_name: str
    domain: str = ""
    industry: str = "Technology / SaaS"
    estimated_size: str = "Unknown"
    summary: str
    pain_points: list[str] = Field(default_factory=list)
    buying_signals: list[str] = Field(default_factory=list)
    mode: Literal["llm", "fallback"] = "fallback"


class LeadQualificationOutput(BaseModel):
    """Combined structured output returned by the qualification LLM call."""

    score: float = Field(ge=0.0, le=100.0)
    tier: Literal["hot", "warm", "cold"]
    summary: str
    reasons: list[str] = Field(default_factory=list)
    recommended_action: str
    outreach_subject: str
    outreach_body: str


class LeadNotFoundError(LookupError):
    """Raised when a requested lead does not exist for the authenticated user."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _has_configured_llm(llm_client: LLMClient | None) -> bool:
    if llm_client is None:
        return False
    status = llm_client.configured_status()
    return any(status.values())


def _select_available_tier(llm_client: LLMClient) -> ModelTier:
    for tier in (ModelTier.SMALL, ModelTier.MID, ModelTier.LARGE):
        try:
            if llm_client.get_provider(tier).is_configured:
                return tier
        except ProviderError:
            continue
    return ModelTier.SMALL


def _extract_email_domain(email: str) -> str:
    if "@" not in email:
        return ""
    return email.rsplit("@", 1)[1].strip().lower()


def _score_to_tier(score: float) -> Literal["hot", "warm", "cold"]:
    if score >= 75.0:
        return "hot"
    if score >= 45.0:
        return "warm"
    return "cold"


def _deterministic_research(lead_data: Mapping[str, Any]) -> CompanyResearchSummary:
    name = str(lead_data.get("name") or "Lead").strip()
    email = str(lead_data.get("email") or "").strip()
    domain = _extract_email_domain(email)
    company = str(lead_data.get("company") or "").strip()
    notes = str(lead_data.get("notes") or "").strip()
    role = str(lead_data.get("role") or "").strip()
    source = str(lead_data.get("source") or "manual").strip()

    if not company:
        if domain and domain not in _FREE_EMAIL_DOMAINS:
            company = domain.split(".", 1)[0].replace("-", " ").title()
        else:
            company = f"{name}'s Team"

    notes_lower = notes.lower()
    if any(k in notes_lower for k in ("fintech", "bank", "payment", "finance")):
        industry = "Financial Services / FinTech"
    elif any(k in notes_lower for k in ("health", "medical", "clinic", "bio")):
        industry = "Healthcare / BioTech"
    elif any(k in notes_lower for k in ("commerce", "retail", "shop", "marketplace")):
        industry = "E-Commerce / Retail"
    elif any(k in notes_lower for k in ("security", "cyber", "compliance", "soc2")):
        industry = "Cybersecurity / Compliance"
    elif any(k in notes_lower for k in ("ai", "ml", "llm", "agent", "data")):
        industry = "AI / Data Infrastructure"
    else:
        industry = "B2B Software / SaaS"

    if any(k in notes_lower for k in ("enterprise", "global", "1000", "500+", "fortune")):
        estimated_size = "Enterprise (500+ employees)"
    elif any(k in notes_lower for k in ("team", "series b", "mid-market", "100", "200")):
        estimated_size = "Mid-Market (50-499 employees)"
    elif domain and domain not in _FREE_EMAIL_DOMAINS:
        estimated_size = "SMB / Growth (10-100 employees)"
    else:
        estimated_size = "Early / Unverified"

    pain_points: list[str] = []
    if "rag" in notes_lower or "document" in notes_lower or "knowledge" in notes_lower:
        pain_points.append("Needs accurate grounded retrieval over internal documents.")
    if "cost" in notes_lower or "latency" in notes_lower or "token" in notes_lower:
        pain_points.append("Looking to optimize LLM inference spend and latency.")
    if "approval" in notes_lower or "compliance" in notes_lower or "soc2" in notes_lower:
        pain_points.append("Requires human-in-the-loop controls and auditability.")
    if "automation" in notes_lower or "workflow" in notes_lower or "webhook" in notes_lower:
        pain_points.append("Seeking reliable, idempotent multi-step workflow automation.")
    if not pain_points:
        pain_points.append("Evaluating production AI agent orchestration and observability.")

    buying_signals: list[str] = []
    if source.lower() in _HIGH_INTENT_SOURCES:
        buying_signals.append(f"High-intent acquisition channel: {source}.")
    if role:
        buying_signals.append(f"Contact role identified: {role}.")
    if domain and domain not in _FREE_EMAIL_DOMAINS:
        buying_signals.append(f"Verified corporate domain: {domain}.")
    if any(k in notes_lower for k in ("budget", "urgent", "pilot", "poc", "demo", "q1", "q2", "q3", "q4")):
        buying_signals.append("Active evaluation timeline or commercial intent noted.")
    if not buying_signals:
        buying_signals.append("Inbound inquiry submitted; requires discovery qualification.")

    summary = (
        f"{company} operates in {industry} ({estimated_size}). "
        f"Inbound contact {name}"
        f"{f' ({role})' if role else ''} arrived via {source}. "
        f"Primary focus: {pain_points[0]}"
    )

    return CompanyResearchSummary(
        company_name=company,
        domain=domain,
        industry=industry,
        estimated_size=estimated_size,
        summary=summary,
        pain_points=pain_points,
        buying_signals=buying_signals,
        mode="fallback",
    )


def _deterministic_qualification(
    lead_data: Mapping[str, Any],
    research: CompanyResearchSummary,
) -> LeadQualificationOutput:
    name = str(lead_data.get("name") or "there").strip()
    role = str(lead_data.get("role") or "").strip().lower()
    email = str(lead_data.get("email") or "").strip()
    domain = _extract_email_domain(email)
    source = str(lead_data.get("source") or "manual").strip().lower()
    notes = str(lead_data.get("notes") or "").strip().lower()

    score = 18.0
    reasons: list[str] = []

    if domain and domain not in _FREE_EMAIL_DOMAINS:
        score += 14.0
        reasons.append(f"Corporate email domain ({domain})")
    elif domain in _FREE_EMAIL_DOMAINS:
        reasons.append("Personal email domain (lower initial firmographic confidence)")

    if str(lead_data.get("company") or "").strip():
        score += 8.0
        reasons.append(f"Organization identified: {research.company_name}")

    role_matched = False
    for keyword, points, label in _SENIOR_ROLE_KEYWORDS:
        if keyword in role:
            score += points
            reasons.append(label)
            role_matched = True
            break
    if not role_matched and role:
        score += 6.0
        reasons.append(f"Role provided: {lead_data.get('role')}")

    if source in _HIGH_INTENT_SOURCES:
        score += 12.0
        reasons.append(f"High-intent source channel ({source})")
    else:
        score += 4.0

    note_hits = 0
    for keyword, points, label in _INTENT_NOTE_KEYWORDS:
        if keyword in notes and note_hits < 3:
            score += points
            reasons.append(label)
            note_hits += 1

    final_score = round(max(0.0, min(100.0, score)), 1)
    tier = _score_to_tier(final_score)

    if tier == "hot":
        recommended_action = (
            "Approve drafted outreach email immediately and offer a tailored architecture demo within 24 hours."
        )
    elif tier == "warm":
        recommended_action = (
            "Review and approve drafted follow-up email with a relevant case study and discovery call link."
        )
    else:
        recommended_action = (
            "Approve light-touch nurture email or route to automated educational drip sequence."
        )

    first_name = name.split()[0] if name else "there"
    subject = f"Next steps for {research.company_name} with AgentForge"
    primary_pain = research.pain_points[0] if research.pain_points else "reliable AI workflows"
    body = (
        f"Hi {first_name},\n\n"
        f"Thanks for reaching out about {research.company_name}. "
        f"From what you shared, it sounds like a top priority is addressing: {primary_pain}\n\n"
        f"AgentForge helps {research.industry} teams ship grounded RAG, tiered LLM cost routing, "
        f"and human-in-the-loop workflow automations with full trace observability.\n\n"
        f"Would you be open to a quick 20-minute walkthrough this week?\n\n"
        f"Best,\nAgentForge Team"
    )

    if not reasons:
        reasons.append("Baseline inbound inquiry scored via deterministic qualification rubric.")

    return LeadQualificationOutput(
        score=final_score,
        tier=tier,
        summary=research.summary,
        reasons=reasons[:6],
        recommended_action=recommended_action,
        outreach_subject=subject,
        outreach_body=body,
    )


async def research_company(
    lead_data: Mapping[str, Any],
    *,
    llm_client: LLMClient | None = None,
) -> CompanyResearchSummary:
    """Enrich lead company context using structured LLM output or deterministic fallback."""
    fallback = _deterministic_research(lead_data)
    client = llm_client
    if client is None:
        try:
            client = get_llm_client()
        except Exception:
            return fallback

    if not _has_configured_llm(client):
        return fallback

    tier = _select_available_tier(client)
    prompt = (
        "Analyze the following inbound sales lead and produce a concise, factual company "
        "research brief. Do not fabricate financial metrics or confidential facts.\n\n"
        f"Name: {lead_data.get('name', '')}\n"
        f"Email: {lead_data.get('email', '')}\n"
        f"Company: {lead_data.get('company', '')}\n"
        f"Role: {lead_data.get('role', '')}\n"
        f"Source: {lead_data.get('source', '')}\n"
        f"Notes: {lead_data.get('notes', '')}\n"
    )
    try:
        parsed, _ = await generate_structured(
            client,
            response_model=CompanyResearchSummary,
            messages=[
                LLMMessage(
                    role="system",
                    content="You are a B2B revenue research analyst. Return grounded, structured JSON only.",
                ),
                LLMMessage(role="user", content=prompt),
            ],
            tier=tier,
            max_retries=2,
        )
        return parsed.model_copy(update={"mode": "llm"})
    except (ProviderError, StructuredOutputError, Exception):
        return fallback


async def qualify_lead(
    lead_data: Mapping[str, Any],
    *,
    research: CompanyResearchSummary | None = None,
    llm_client: LLMClient | None = None,
) -> tuple[LeadQualificationOutput, CompanyResearchSummary, Literal["llm", "fallback"]]:
    """Score a lead, summarize fit, and draft HITL outreach copy.

    Uses ``generate_structured()`` when a provider key is configured, and falls
    back cleanly to a deterministic scoring rubric otherwise.
    """
    brief = research or await research_company(lead_data, llm_client=llm_client)
    fallback = _deterministic_qualification(lead_data, brief)

    client = llm_client
    if client is None:
        try:
            client = get_llm_client()
        except Exception:
            return fallback, brief, "fallback"

    if not _has_configured_llm(client):
        return fallback, brief, "fallback"

    tier = _select_available_tier(client)
    prompt = (
        "Score this B2B lead from 0 to 100 and classify tier as 'hot' (>=75), 'warm' (45-74), "
        "or 'cold' (<45). Provide concise scoring reasons, a recommended next action, and a "
        "personalized outreach email draft (subject + body) that will be reviewed by a human "
        "before sending.\n\n"
        f"Lead:\n"
        f"- Name: {lead_data.get('name', '')}\n"
        f"- Email: {lead_data.get('email', '')}\n"
        f"- Company: {lead_data.get('company', '') or brief.company_name}\n"
        f"- Role: {lead_data.get('role', '')}\n"
        f"- Source: {lead_data.get('source', '')}\n"
        f"- Notes: {lead_data.get('notes', '')}\n\n"
        f"Research Brief:\n"
        f"- Industry: {brief.industry}\n"
        f"- Estimated Size: {brief.estimated_size}\n"
        f"- Summary: {brief.summary}\n"
        f"- Buying Signals: {', '.join(brief.buying_signals)}\n"
        f"- Pain Points: {', '.join(brief.pain_points)}\n"
    )
    try:
        parsed, _ = await generate_structured(
            client,
            response_model=LeadQualificationOutput,
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are an expert B2B sales qualification agent. Output strict JSON matching "
                        "the requested schema. Never include ungrounded claims."
                    ),
                ),
                LLMMessage(role="user", content=prompt),
            ],
            tier=tier,
            max_retries=2,
        )
        # Ensure tier stays consistent with numeric score.
        aligned = parsed.model_copy(update={"tier": _score_to_tier(parsed.score)})
        return aligned, brief, "llm"
    except (ProviderError, StructuredOutputError, Exception):
        return fallback, brief, "fallback"


async def create_lead(
    db: DatabaseBackend,
    user_id: str,
    payload: Mapping[str, Any],
) -> LeadRecord:
    """Create and persist a new lead scoped to ``user_id``."""
    raw = dict(payload)
    raw["id"] = str(raw.get("id") or new_id())
    raw["user_id"] = str(user_id)
    raw.setdefault("name", "Unnamed Lead")
    raw.setdefault("email", "")
    raw.setdefault("company", "")
    raw.setdefault("role", "")
    raw.setdefault("source", "manual")
    raw.setdefault("notes", "")
    raw.setdefault("status", "new")
    raw.setdefault("score_reasons", [])
    raw.setdefault("metadata", {})
    lead = LeadRecord.model_validate(raw)
    stored = await db.insert("leads", user_id, lead.model_dump(mode="json"))
    return LeadRecord.model_validate(stored)


async def get_lead(
    db: DatabaseBackend,
    user_id: str,
    lead_id: str,
) -> LeadRecord | None:
    """Fetch a single lead owned by ``user_id``."""
    row = await db.get("leads", user_id, lead_id)
    if row is None:
        return None
    return LeadRecord.model_validate(row)


async def list_leads(
    db: DatabaseBackend,
    user_id: str,
    *,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[LeadRecord], int]:
    """Return paginated leads owned by ``user_id`` and the total matching count."""
    filters = {"status": status} if status else None
    all_rows = await db.list("leads", user_id, filters=filters, limit=1000, offset=0)
    total = len(all_rows)
    page = all_rows[offset : offset + limit]
    return [LeadRecord.model_validate(row) for row in page], total


async def draft_outreach_approval(
    db: DatabaseBackend,
    user_id: str,
    *,
    lead: LeadRecord,
    qualification: LeadQualificationOutput,
    research: CompanyResearchSummary,
    approval_tool: str = "send_outreach_email",
    workflow_run_id: str | None = None,
) -> ApprovalRecord:
    """Enqueue an AI-drafted outreach email into ``approvals`` for HITL review."""
    approval = ApprovalRecord(
        user_id=user_id,
        tool_name=approval_tool,
        tool_args={
            "to": lead.email,
            "recipient_name": lead.name,
            "company": research.company_name,
            "subject": qualification.outreach_subject,
            "body": qualification.outreach_body,
            "tier": qualification.tier,
            "score": qualification.score,
        },
        reason=(
            f"HITL review required before sending outreach email to {lead.name} "
            f"({research.company_name}) — {qualification.tier.upper()} lead ({qualification.score}/100)."
        ),
        status=ApprovalStatus.PENDING,
        paused_state={
            "source": "automation_workflow",
            "template_id": LEAD_WORKFLOW_TEMPLATE_ID,
            "workflow_run_id": workflow_run_id,
            "lead_id": lead.id,
            "research_summary": research.summary,
            "recommended_action": qualification.recommended_action,
            "reasons": qualification.reasons,
        },
    )
    stored = await db.insert("approvals", user_id, approval.model_dump(mode="json"))
    return ApprovalRecord.model_validate(stored)


async def score_lead(
    db: DatabaseBackend,
    user_id: str,
    lead_id: str,
    *,
    llm_client: LLMClient | None = None,
) -> LeadScoreResult:
    """Score an existing lead, update its record in Postgres/memory, and return ``LeadScoreResult``."""
    lead = await get_lead(db, user_id, lead_id)
    if lead is None:
        raise LeadNotFoundError(f"Lead {lead_id!r} not found.")

    qualification, research, mode = await qualify_lead(
        lead.model_dump(mode="json"),
        llm_client=llm_client,
    )

    updated_metadata = dict(lead.metadata)
    updated_metadata.update(
        {
            "summary": qualification.summary,
            "recommended_action": qualification.recommended_action,
            "scoring_mode": mode,
            "scored_at": _utc_now().isoformat(),
            "research": research.model_dump(mode="json"),
            "draft_outreach": {
                "subject": qualification.outreach_subject,
                "body": qualification.outreach_body,
            },
        }
    )

    next_status = lead.status
    if lead.status == "new":
        next_status = "qualified" if qualification.score >= 45.0 else "new"

    await db.update(
        "leads",
        user_id,
        lead.id,
        {
            "score": qualification.score,
            "tier": qualification.tier,
            "score_reasons": qualification.reasons,
            "status": next_status,
            "metadata": updated_metadata,
        },
    )

    return LeadScoreResult(
        lead_id=lead.id,
        score=qualification.score,
        tier=qualification.tier,
        reasons=qualification.reasons,
        recommended_action=qualification.recommended_action,
    )


def build_lead_workflow_request() -> AutomationCreateRequest:
    """Return the pre-built **Lead Research & HITL Outreach** automation template."""
    return AutomationCreateRequest(
        name="Lead Research & HITL Outreach",
        description=(
            "End-to-end inbound lead pipeline: researches the company, generates a structured "
            "summary and qualification score, saves the enriched lead, and drafts an outreach "
            "email queued for Human-in-the-Loop approval."
        ),
        trigger_type=TriggerType.WEBHOOK,
        trigger_config={
            "trigger_kind": "form",
            "template_id": LEAD_WORKFLOW_TEMPLATE_ID,
            "source": "inbound_lead_form",
            "description": "Triggers on new inbound lead form submission or webhook event.",
            "sample_payload": {
                "event": "lead.created",
                "data": {
                    "name": "Maya Patel",
                    "email": "maya.patel@northstarcloud.io",
                    "company": "Northstar Cloud",
                    "role": "VP of Engineering",
                    "source": "demo",
                    "notes": "Enterprise team of 120 engineers evaluating an AI workflow pilot for Q2 with SOC2 needs.",
                },
            },
        },
        steps=[
            WorkflowStep(
                id="research_company",
                name="Research Company",
                action_type="tool",
                config={
                    "task": "research_company",
                    "role": "agent",
                    "depends_on": [],
                    "description": "Enrich organization profile, industry, pain points, and buying signals.",
                },
                max_retries=2,
            ),
            WorkflowStep(
                id="summarize_and_score",
                name="Structured Summary & Score",
                action_type="score_lead",
                config={
                    "task": "summarize_and_score",
                    "role": "agent",
                    "depends_on": ["research_company"],
                    "description": "Generate structured qualification summary, score (0-100), tier, and outreach draft.",
                },
                max_retries=2,
            ),
            WorkflowStep(
                id="save_lead",
                name="Save Lead to Pipeline",
                action_type="tool",
                config={
                    "task": "save_lead",
                    "role": "action",
                    "depends_on": ["summarize_and_score"],
                    "description": "Persist the enriched and scored lead into the leads table.",
                },
                max_retries=2,
            ),
            WorkflowStep(
                id="draft_outreach_hitl",
                name="Draft Outreach Email (HITL)",
                action_type="tool",
                config={
                    "task": "draft_outreach_hitl",
                    "role": "action",
                    "approval_tool": "send_outreach_email",
                    "depends_on": ["save_lead"],
                    "description": "Queue the drafted outreach email in approvals for human review before sending.",
                },
                max_retries=1,
            ),
        ],
        is_active=True,
    )
