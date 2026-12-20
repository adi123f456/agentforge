"""Declarative Workflow JSON execution engine with DAG ordering, idempotency, and retries.

Executes ``trigger -> agent -> actions`` workflows defined by
``WorkflowDefinition`` and ``WorkflowStep`` contracts. Supports trigger kinds
``webhook``, ``cron``, ``email``, and ``form`` (mapped cleanly onto the Stage 0
``TriggerType`` enum stored in Postgres), enforces idempotent execution via
``automation_runs.idempotency_key`` (handling ``DuplicateRecordError``), and
tracks per-step retry counts with exponential backoff metadata.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from app.automations.leads import (
    CompanyResearchSummary,
    LeadQualificationOutput,
    create_lead,
    draft_outreach_approval,
    qualify_lead,
    research_company,
    score_lead,
)
from app.automations.scheduler import CronValidationError, next_run_time, parse_cron
from app.automations.security import is_safe_outbound_url
from app.core.database import DatabaseBackend, DuplicateRecordError
from app.core.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    AutomationRecord,
    AutomationRunRecord,
    LeadRecord,
    LLMMessage,
    ModelTier,
    TriggerType,
    WorkflowDefinition,
    WorkflowStep,
    new_id,
)
from app.llm import LLMClient, ProviderError, get_llm_client

SUPPORTED_TRIGGER_KINDS = (
    "webhook",
    "cron",
    "email",
    "form",
    "schedule",
    "manual",
    "event",
)

TRIGGER_KIND_TO_ENUM: dict[str, TriggerType] = {
    "webhook": TriggerType.WEBHOOK,
    "cron": TriggerType.SCHEDULE,
    "schedule": TriggerType.SCHEDULE,
    "email": TriggerType.EVENT,
    "form": TriggerType.WEBHOOK,
    "event": TriggerType.EVENT,
    "manual": TriggerType.MANUAL,
}

StepHandler = Callable[
    [WorkflowStep, dict[str, Any]],
    Awaitable[dict[str, Any]],
]


class WorkflowValidationError(ValueError):
    """Raised when a workflow definition has invalid trigger config or DAG cycles."""


@dataclass
class ExecutionResult:
    """Wrapper returned by ``execute_automation()`` with deduplication flag."""

    run: AutomationRunRecord
    replayed: bool = False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso() -> str:
    return _utc_now().isoformat()


def normalize_trigger_type(
    trigger_type: TriggerType | str,
    trigger_config: Mapping[str, Any] | None = None,
) -> tuple[TriggerType, str]:
    """Normalize a trigger enum or extended trigger label (e.g. ``cron``, ``email``, ``form``).

    Returns ``(canonical_enum, logical_trigger_kind)``.
    """
    cfg = trigger_config or {}
    raw_kind = cfg.get("trigger_kind")
    if isinstance(raw_kind, str) and raw_kind.strip():
        candidate = raw_kind.strip().lower()
    elif isinstance(trigger_type, TriggerType):
        candidate = trigger_type.value
    else:
        candidate = str(trigger_type).strip().lower()

    if candidate not in TRIGGER_KIND_TO_ENUM:
        raise WorkflowValidationError(
            f"Unsupported trigger type {candidate!r}. Allowed: {', '.join(SUPPORTED_TRIGGER_KINDS)}."
        )

    canonical = TRIGGER_KIND_TO_ENUM[candidate]
    return canonical, candidate


def validate_trigger_config(
    trigger_type: TriggerType | str,
    trigger_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate trigger settings (including cron expressions) and enrich metadata."""
    cfg = dict(trigger_config or {})
    canonical, kind = normalize_trigger_type(trigger_type, cfg)
    cfg["trigger_kind"] = kind

    if kind == "cron" or canonical == TriggerType.SCHEDULE:
        cron_expr = str(cfg.get("cron") or cfg.get("schedule") or "").strip()
        if not cron_expr:
            raise WorkflowValidationError(
                "Cron/schedule automations require a 'cron' expression in trigger_config."
            )
        try:
            parse_cron(cron_expr)
            cfg["cron"] = cron_expr
            cfg["next_run_at"] = next_run_time(cron_expr).isoformat()
        except CronValidationError as exc:
            raise WorkflowValidationError(str(exc)) from exc

    return cfg


def build_execution_order(definition: WorkflowDefinition) -> list[WorkflowStep]:
    """Validate step dependencies and return steps in topological DAG order.

    If no step specifies ``config["depends_on"]``, preserves sequential list order.
    Raises ``WorkflowValidationError`` on duplicate IDs, unknown dependencies, or cycles.
    """
    steps = definition.steps
    if not steps:
        return []

    by_id: dict[str, WorkflowStep] = {}
    name_to_id: dict[str, str] = {}
    for step in steps:
        if step.id in by_id:
            raise WorkflowValidationError(f"Duplicate workflow step id {step.id!r}.")
        by_id[step.id] = step
        name_to_id.setdefault(step.name, step.id)

    has_explicit_deps = any(
        isinstance(step.config.get("depends_on"), list) and len(step.config["depends_on"]) > 0
        for step in steps
    )
    if not has_explicit_deps:
        return list(steps)

    dependencies: dict[str, list[str]] = {}
    dependents: dict[str, list[str]] = {step.id: [] for step in steps}
    in_degree: dict[str, int] = {step.id: 0 for step in steps}

    for step in steps:
        raw_deps = step.config.get("depends_on") or []
        if not isinstance(raw_deps, list):
            raise WorkflowValidationError(
                f"Step {step.id!r} config.depends_on must be a list of step ids."
            )
        resolved: list[str] = []
        for dep in raw_deps:
            dep_str = str(dep)
            target_id = dep_str if dep_str in by_id else name_to_id.get(dep_str)
            if target_id is None:
                raise WorkflowValidationError(
                    f"Step {step.id!r} depends on unknown step {dep_str!r}."
                )
            if target_id == step.id:
                raise WorkflowValidationError(f"Step {step.id!r} cannot depend on itself.")
            if target_id not in resolved:
                resolved.append(target_id)
                dependents[target_id].append(step.id)
        dependencies[step.id] = resolved
        in_degree[step.id] = len(resolved)

    order_index = {step.id: idx for idx, step in enumerate(steps)}
    ready = sorted([sid for sid, deg in in_degree.items() if deg == 0], key=lambda s: order_index[s])
    ordered: list[WorkflowStep] = []

    while ready:
        current_id = ready.pop(0)
        ordered.append(by_id[current_id])
        for child_id in dependents[current_id]:
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                ready.append(child_id)
        ready.sort(key=lambda s: order_index[s])

    if len(ordered) != len(steps):
        remaining = sorted(set(by_id.keys()) - {s.id for s in ordered})
        raise WorkflowValidationError(
            f"Cycle detected in workflow DAG involving steps: {', '.join(remaining)}."
        )
    return ordered


def compute_backoff_seconds(attempt: int, base_delay: float = 0.25, max_delay: float = 30.0) -> float:
    """Calculate exponential backoff delay in seconds for retry attempt ``attempt`` (1-indexed)."""
    if attempt <= 0:
        return 0.0
    delay = base_delay * (2 ** (attempt - 1))
    return round(min(delay, max_delay), 4)


def derive_idempotency_key(
    automation_id: str,
    explicit_key: str | None,
    payload: Mapping[str, Any] | None = None,
) -> str:
    """Return an explicit idempotency key or generate a unique key for a fresh run."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    raw = json.dumps(
        {
            "automation_id": automation_id,
            "nonce": new_id(),
            "payload": dict(payload or {}),
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"run_{automation_id[:8]}_{digest}"


def _extract_lead_payload(context: dict[str, Any]) -> dict[str, Any]:
    trigger_data = context.get("trigger_payload", {})
    nested = trigger_data.get("data") if isinstance(trigger_data, Mapping) else {}
    if isinstance(nested, Mapping) and isinstance(nested.get("lead"), Mapping):
        return dict(nested["lead"])
    if isinstance(nested, Mapping) and nested:
        return dict(nested)
    if isinstance(trigger_data, Mapping):
        return dict(trigger_data)
    return {}


async def _find_run_by_idempotency_key(
    db: DatabaseBackend,
    user_id: str,
    idempotency_key: str,
) -> AutomationRunRecord | None:
    rows = await db.list(
        "automation_runs",
        user_id,
        filters={"idempotency_key": idempotency_key},
        limit=1,
    )
    if not rows:
        return None
    return AutomationRunRecord.model_validate(rows[0])


async def _default_step_executor(
    step: WorkflowStep,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Execute a built-in declarative workflow step against runtime ``context``."""
    db: DatabaseBackend = context["db"]
    user_id: str = context["user_id"]
    run_id: str = context["run_id"]
    llm_client: LLMClient | None = context.get("llm_client")
    cfg = step.config or {}

    if step.action_type == "tool":
        task = str(cfg.get("task") or "noop").strip().lower()

        if task == "research_company":
            lead_payload = _extract_lead_payload(context)
            brief = await research_company(lead_payload, llm_client=llm_client)
            context["artifacts"]["research"] = brief
            return {
                "task": task,
                "mode": brief.mode,
                "research": brief.model_dump(mode="json"),
            }

        if task == "save_lead":
            lead_payload = _extract_lead_payload(context)
            qualification: LeadQualificationOutput | None = context["artifacts"].get("qualification")
            research: CompanyResearchSummary | None = context["artifacts"].get("research")

            record_data = dict(lead_payload)
            if research is not None:
                record_data["company"] = record_data.get("company") or research.company_name
            metadata = dict(record_data.get("metadata") or {})
            metadata["workflow_run_id"] = run_id
            if research is not None:
                metadata["research"] = research.model_dump(mode="json")
            if qualification is not None:
                record_data["score"] = qualification.score
                record_data["tier"] = qualification.tier
                record_data["score_reasons"] = qualification.reasons
                record_data["status"] = "qualified" if qualification.score >= 45.0 else "new"
                metadata["summary"] = qualification.summary
                metadata["recommended_action"] = qualification.recommended_action
                metadata["draft_outreach"] = {
                    "subject": qualification.outreach_subject,
                    "body": qualification.outreach_body,
                }
            record_data["metadata"] = metadata
            lead = await create_lead(db, user_id, record_data)
            context["artifacts"]["lead"] = lead
            return {
                "task": task,
                "lead_id": lead.id,
                "score": lead.score,
                "tier": lead.tier,
                "status": lead.status,
            }

        if task == "draft_outreach_hitl":
            lead: LeadRecord | None = context["artifacts"].get("lead")
            qualification = context["artifacts"].get("qualification")
            research = context["artifacts"].get("research")
            if lead is None:
                lead = await create_lead(db, user_id, _extract_lead_payload(context))
                context["artifacts"]["lead"] = lead
            if research is None:
                research = await research_company(lead.model_dump(mode="json"), llm_client=llm_client)
                context["artifacts"]["research"] = research
            if qualification is None:
                qualification, research, _ = await qualify_lead(
                    lead.model_dump(mode="json"),
                    research=research,
                    llm_client=llm_client,
                )
                context["artifacts"]["qualification"] = qualification
            approval_tool = str(cfg.get("approval_tool") or "send_outreach_email")
            approval = await draft_outreach_approval(
                db,
                user_id,
                lead=lead,
                qualification=qualification,
                research=research,
                approval_tool=approval_tool,
                workflow_run_id=run_id,
            )
            context["artifacts"]["approval"] = approval
            return {
                "task": task,
                "approval_id": approval.id,
                "approval_status": approval.status.value,
                "tool_name": approval.tool_name,
                "subject": qualification.outreach_subject,
                "recipient": lead.email,
            }

        # Generic transform/passthrough tool
        return {
            "task": task,
            "received_keys": sorted(context.get("trigger_payload", {}).keys()),
            "previous_steps": list(context.get("step_results", {}).keys()),
        }

    if step.action_type == "score_lead":
        lead_payload = _extract_lead_payload(context)
        existing_lead_id = lead_payload.get("lead_id") or cfg.get("lead_id")
        if existing_lead_id and not context["artifacts"].get("research"):
            scored = await score_lead(db, user_id, str(existing_lead_id), llm_client=llm_client)
            return {
                "lead_id": scored.lead_id,
                "score": scored.score,
                "tier": scored.tier,
                "reasons": scored.reasons,
                "recommended_action": scored.recommended_action,
            }
        research = context["artifacts"].get("research")
        qualification, brief, mode = await qualify_lead(
            lead_payload,
            research=research,
            llm_client=llm_client,
        )
        context["artifacts"]["research"] = brief
        context["artifacts"]["qualification"] = qualification
        return {
            "mode": mode,
            "score": qualification.score,
            "tier": qualification.tier,
            "summary": qualification.summary,
            "reasons": qualification.reasons,
            "recommended_action": qualification.recommended_action,
            "outreach_subject": qualification.outreach_subject,
        }

    if step.action_type == "llm":
        prompt_template = str(cfg.get("prompt") or "Summarize the incoming workflow payload.")
        tier_raw = str(cfg.get("tier") or ModelTier.SMALL.value).lower()
        tier = ModelTier(tier_raw) if tier_raw in {t.value for t in ModelTier} else ModelTier.SMALL
        payload_preview = json.dumps(context.get("trigger_payload", {}), default=str)[:2000]
        client = llm_client
        if client is None:
            try:
                client = get_llm_client()
            except Exception:
                client = None
        if client is not None and any(client.configured_status().values()):
            try:
                response = await client.chat(
                    f"{prompt_template}\n\nPayload:\n{payload_preview}",
                    tier=tier,
                    system=str(cfg.get("system") or "You are an automation workflow assistant."),
                    max_tokens=int(cfg.get("max_tokens", 512)),
                )
                return {
                    "mode": "llm",
                    "provider": response.provider,
                    "model": response.model,
                    "content": response.content,
                    "cost_usd": response.cost_usd,
                }
            except ProviderError:
                pass
        return {
            "mode": "fallback",
            "prompt": prompt_template,
            "content": f"Processed workflow step '{step.name}' with payload snapshot ({len(payload_preview)} chars).",
        }

    if step.action_type == "webhook_call":
        url = str(cfg.get("url") or "").strip()
        dry_run = bool(cfg.get("dry_run", not bool(url)))
        if dry_run or not url:
            return {
                "status": "simulated",
                "url": url or "(not configured)",
                "method": str(cfg.get("method") or "POST").upper(),
            }
        if not is_safe_outbound_url(url):
            raise ValueError(f"Unsafe outbound webhook URL rejected: {url!r}.")
        method = str(cfg.get("method") or "POST").upper()
        timeout = float(cfg.get("timeout_seconds", 10.0))
        body = {
            "automation_id": context["automation"].id,
            "run_id": run_id,
            "step": step.name,
            "payload": context.get("trigger_payload", {}),
            "results": context.get("step_results", {}),
        }
        async with httpx.AsyncClient(timeout=timeout) as http_client:
            resp = await http_client.request(method, url, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"Outbound webhook failed with HTTP {resp.status_code}.")
        return {
            "status": "sent",
            "url": url,
            "status_code": resp.status_code,
        }

    if step.action_type == "notify":
        channel = str(cfg.get("channel") or "in_app")
        message = str(cfg.get("message") or f"Workflow '{context['automation'].name}' step '{step.name}' completed.")
        result: dict[str, Any] = {
            "channel": channel,
            "message": message,
            "delivered_at": _utc_iso(),
        }
        if cfg.get("requires_approval"):
            approval = ApprovalRecord(
                user_id=user_id,
                tool_name=str(cfg.get("approval_tool") or "send_notification"),
                tool_args={"channel": channel, "message": message},
                reason=f"Approval requested by workflow step '{step.name}'.",
                status=ApprovalStatus.PENDING,
                paused_state={"workflow_run_id": run_id, "step_id": step.id},
            )
            stored = await db.insert("approvals", user_id, approval.model_dump(mode="json"))
            result["approval_id"] = stored["id"]
        return result

    raise ValueError(f"Unsupported workflow action_type {step.action_type!r}.")


async def _run_step_with_retries(
    step: WorkflowStep,
    context: dict[str, Any],
    executor: StepHandler,
) -> tuple[dict[str, Any], bool]:
    """Execute a single step with retry tracking and exponential backoff metadata.

    Returns ``(step_output_record, succeeded)``.
    """
    max_retries = max(0, int(step.max_retries))
    base_delay = float(step.config.get("backoff_base_seconds", 0.5))
    max_delay = float(step.config.get("backoff_max_seconds", 30.0))
    sleep_enabled = bool(step.config.get("sleep_on_retry", False))

    started_at = _utc_iso()
    attempts = 0
    retry_history: list[dict[str, Any]] = []
    last_error: str | None = None

    for attempt in range(1, max_retries + 2):
        attempts = attempt
        try:
            output = await executor(step, context)
            completed_at = _utc_iso()
            record = {
                "step_id": step.id,
                "name": step.name,
                "action_type": step.action_type,
                "role": str(step.config.get("role") or ("agent" if step.action_type in {"llm", "score_lead"} else "action")),
                "depends_on": list(step.config.get("depends_on") or []),
                "status": "succeeded",
                "attempts": attempts,
                "retry_count": attempts - 1,
                "max_retries": max_retries,
                "backoff_base_seconds": base_delay,
                "retry_history": retry_history,
                "started_at": started_at,
                "completed_at": completed_at,
                "output": output,
                "error": None,
            }
            return record, True
        except Exception as exc:
            last_error = str(exc)
            if attempt <= max_retries:
                backoff = compute_backoff_seconds(attempt, base_delay=base_delay, max_delay=max_delay)
                retry_history.append(
                    {
                        "attempt": attempt,
                        "error": last_error,
                        "backoff_seconds": backoff,
                        "timestamp": _utc_iso(),
                    }
                )
                if sleep_enabled and backoff > 0:
                    await asyncio.sleep(min(backoff, 5.0))
            else:
                retry_history.append(
                    {
                        "attempt": attempt,
                        "error": last_error,
                        "backoff_seconds": 0.0,
                        "timestamp": _utc_iso(),
                    }
                )

    record = {
        "step_id": step.id,
        "name": step.name,
        "action_type": step.action_type,
        "role": str(step.config.get("role") or ("agent" if step.action_type in {"llm", "score_lead"} else "action")),
        "depends_on": list(step.config.get("depends_on") or []),
        "status": "failed",
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "max_retries": max_retries,
        "backoff_base_seconds": base_delay,
        "retry_history": retry_history,
        "started_at": started_at,
        "completed_at": _utc_iso(),
        "output": None,
        "error": last_error,
    }
    return record, False


async def execute_automation(
    db: DatabaseBackend,
    user_id: str,
    automation: AutomationRecord,
    *,
    trigger_payload: Mapping[str, Any] | None = None,
    idempotency_key: str | None = None,
    llm_client: LLMClient | None = None,
    step_handlers: Mapping[str, StepHandler] | None = None,
) -> ExecutionResult:
    """Execute an automation workflow with strict idempotency and retry tracking.

    When an ``automation_runs`` record with the same ``idempotency_key`` already
    exists (caught via ``DuplicateRecordError``), returns that existing run with
    ``replayed=True`` without re-executing any step.
    """
    payload_dict = dict(trigger_payload or {})
    key = derive_idempotency_key(automation.id, idempotency_key, payload_dict)

    max_run_retries = max((s.max_retries for s in automation.steps), default=0)
    started_at = _utc_now()
    initial_run = AutomationRunRecord(
        user_id=user_id,
        automation_id=automation.id,
        idempotency_key=key,
        status="running",
        retry_count=0,
        max_retries=max_run_retries,
        trigger_payload=payload_dict,
        step_outputs=[],
        started_at=started_at,
    )

    try:
        stored_run = await db.insert(
            "automation_runs",
            user_id,
            initial_run.model_dump(mode="json"),
        )
    except DuplicateRecordError:
        existing = await _find_run_by_idempotency_key(db, user_id, key)
        if existing is not None:
            return ExecutionResult(run=existing, replayed=True)
        # Re-raise if key collides with another user's run so tenant data never leaks.
        raise

    run_record = AutomationRunRecord.model_validate(stored_run)

    definition = WorkflowDefinition(steps=automation.steps)
    try:
        ordered_steps = build_execution_order(definition)
    except WorkflowValidationError as exc:
        failed_patch = {
            "status": "failed",
            "error": str(exc),
            "completed_at": _utc_iso(),
            "step_outputs": [],
        }
        updated = await db.update("automation_runs", user_id, run_record.id, failed_patch)
        return ExecutionResult(run=AutomationRunRecord.model_validate(updated or {**stored_run, **failed_patch}))

    context: dict[str, Any] = {
        "db": db,
        "user_id": user_id,
        "automation": automation,
        "run_id": run_record.id,
        "trigger_payload": payload_dict,
        "step_results": {},
        "artifacts": {},
        "llm_client": llm_client,
    }

    step_outputs: list[dict[str, Any]] = []
    total_retries = 0
    failed_error: str | None = None
    halted = False

    for step in ordered_steps:
        if halted:
            step_outputs.append(
                {
                    "step_id": step.id,
                    "name": step.name,
                    "action_type": step.action_type,
                    "status": "skipped",
                    "attempts": 0,
                    "retry_count": 0,
                    "max_retries": step.max_retries,
                    "retry_history": [],
                    "started_at": _utc_iso(),
                    "completed_at": _utc_iso(),
                    "output": None,
                    "error": "Skipped due to upstream step failure.",
                }
            )
            continue

        handler = (step_handlers or {}).get(step.id) or (step_handlers or {}).get(step.action_type) or _default_step_executor
        step_record, ok = await _run_step_with_retries(step, context, handler)
        step_outputs.append(step_record)
        total_retries += int(step_record["retry_count"])

        if ok:
            context["step_results"][step.id] = step_record["output"]
        else:
            failed_error = f"Step '{step.name}' failed after {step_record['attempts']} attempt(s): {step_record['error']}"
            halted = True

    final_status = "failed" if failed_error else "succeeded"
    patch = {
        "status": final_status,
        "retry_count": total_retries,
        "step_outputs": step_outputs,
        "error": failed_error,
        "completed_at": _utc_iso(),
    }
    updated = await db.update("automation_runs", user_id, run_record.id, patch)
    final_run = AutomationRunRecord.model_validate(updated or {**stored_run, **patch})
    return ExecutionResult(run=final_run, replayed=False)
