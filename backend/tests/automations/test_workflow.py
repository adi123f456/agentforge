"""Unit tests for the workflow DAG engine, idempotency, retries, and lead qualification flow."""

from __future__ import annotations

import json
import pytest

from app.automations.leads import build_lead_workflow_request, score_lead
from app.automations.workflow import (
    WorkflowValidationError,
    build_execution_order,
    compute_backoff_seconds,
    execute_automation,
    normalize_trigger_type,
    validate_trigger_config,
)
from app.core.database import DuplicateRecordError, InMemoryDatabase
from app.core.schemas import (
    AutomationRecord,
    LLMRequest,
    LLMResponse,
    ModelTier,
    TokenUsage,
    TriggerType,
    WorkflowDefinition,
    WorkflowStep,
)
from app.llm.base import LLMClient, LLMProvider


class FakeStructuredProvider(LLMProvider):
    """Test double returning deterministic JSON responses per schema prompt."""

    provider_name = "fake"
    tier = ModelTier.SMALL
    default_model = "fake-small"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return True

    async def generate(self, request: LLMRequest) -> LLMResponse:
        content = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return LLMResponse(
            content=content,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=40, total_tokens=60),
            cost_usd=0.0001,
            latency_ms=12.0,
        )


def test_trigger_normalization_supports_webhook_cron_email_form() -> None:
    assert normalize_trigger_type("webhook") == (TriggerType.WEBHOOK, "webhook")
    assert normalize_trigger_type("cron") == (TriggerType.SCHEDULE, "cron")
    assert normalize_trigger_type("email") == (TriggerType.EVENT, "email")
    assert normalize_trigger_type("form") == (TriggerType.WEBHOOK, "form")

    cfg = validate_trigger_config(TriggerType.SCHEDULE, {"trigger_kind": "cron", "cron": "0 9 * * MON-FRI"})
    assert cfg["trigger_kind"] == "cron"
    assert "next_run_at" in cfg

    with pytest.raises(WorkflowValidationError):
        validate_trigger_config("cron", {"cron": "invalid"})

    with pytest.raises(WorkflowValidationError):
        validate_trigger_config("sms", {})


def test_dag_execution_order_and_cycle_detection() -> None:
    definition = WorkflowDefinition(
        steps=[
            WorkflowStep(id="notify", name="Notify", action_type="notify", config={"depends_on": ["score"]}),
            WorkflowStep(id="score", name="Score", action_type="score_lead", config={"depends_on": ["research"]}),
            WorkflowStep(id="research", name="Research", action_type="tool", config={"depends_on": []}),
        ]
    )
    ordered = [s.id for s in build_execution_order(definition)]
    assert ordered == ["research", "score", "notify"]

    cyclic = WorkflowDefinition(
        steps=[
            WorkflowStep(id="a", name="A", action_type="tool", config={"depends_on": ["b"]}),
            WorkflowStep(id="b", name="B", action_type="tool", config={"depends_on": ["a"]}),
        ]
    )
    with pytest.raises(WorkflowValidationError, match="Cycle detected"):
        build_execution_order(cyclic)

    unknown = WorkflowDefinition(
        steps=[WorkflowStep(id="a", name="A", action_type="tool", config={"depends_on": ["ghost"]})]
    )
    with pytest.raises(WorkflowValidationError, match="unknown step"):
        build_execution_order(unknown)


@pytest.mark.asyncio
async def test_idempotency_deduplication_prevents_double_execution() -> None:
    db = InMemoryDatabase()
    automation = AutomationRecord(
        user_id="user-1",
        name="Idempotent Test",
        trigger_type=TriggerType.WEBHOOK,
        steps=[WorkflowStep(id="step1", name="Step 1", action_type="tool", max_retries=1)],
    )
    call_count = 0

    async def handler(step: WorkflowStep, ctx: dict) -> dict:
        nonlocal call_count
        call_count += 1
        return {"ok": True, "count": call_count}

    first = await execute_automation(
        db,
        "user-1",
        automation,
        trigger_payload={"event": "test"},
        idempotency_key="idem-key-123",
        step_handlers={"step1": handler},
    )
    assert first.replayed is False
    assert first.run.status == "succeeded"
    assert call_count == 1

    second = await execute_automation(
        db,
        "user-1",
        automation,
        trigger_payload={"event": "test"},
        idempotency_key="idem-key-123",
        step_handlers={"step1": handler},
    )
    assert second.replayed is True
    assert second.run.id == first.run.id
    assert call_count == 1

    # Different user reusing the same global unique key must NOT read user-1's run
    with pytest.raises(DuplicateRecordError):
        await execute_automation(
            db,
            "user-2",
            automation.model_copy(update={"user_id": "user-2"}),
            idempotency_key="idem-key-123",
            step_handlers={"step1": handler},
        )


@pytest.mark.asyncio
async def test_step_retries_with_exponential_backoff_metadata() -> None:
    db = InMemoryDatabase()
    automation = AutomationRecord(
        user_id="user-1",
        name="Retry Test",
        trigger_type=TriggerType.MANUAL,
        steps=[
            WorkflowStep(
                id="flaky",
                name="Flaky Step",
                action_type="tool",
                max_retries=2,
                config={"backoff_base_seconds": 0.5},
            ),
            WorkflowStep(id="after", name="After Step", action_type="notify", max_retries=0),
        ],
    )
    attempts = 0

    async def flaky_succeeds(step: WorkflowStep, ctx: dict) -> dict:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError(f"transient failure #{attempts}")
        return {"recovered": True}

    res = await execute_automation(db, "user-1", automation, step_handlers={"flaky": flaky_succeeds})
    assert res.run.status == "succeeded"
    assert res.run.retry_count == 2
    step_out = res.run.step_outputs[0]
    assert step_out["attempts"] == 3
    assert [h["backoff_seconds"] for h in step_out["retry_history"]] == [0.5, 1.0]
    assert compute_backoff_seconds(3, base_delay=0.5) == 2.0

    # Now verify exhausting retries marks run failed and skips downstream step
    async def always_fails(step: WorkflowStep, ctx: dict) -> dict:
        raise RuntimeError("hard outage")

    failed_res = await execute_automation(db, "user-1", automation, step_handlers={"flaky": always_fails})
    assert failed_res.run.status == "failed"
    assert failed_res.run.retry_count == 2
    assert failed_res.run.error is not None and "Flaky Step" in failed_res.run.error
    assert failed_res.run.step_outputs[0]["status"] == "failed"
    assert failed_res.run.step_outputs[1]["status"] == "skipped"


@pytest.mark.asyncio
async def test_full_lead_workflow_fallback_creates_lead_and_hitl_approval() -> None:
    db = InMemoryDatabase()
    template = build_lead_workflow_request()
    automation = AutomationRecord(
        user_id="user-sales",
        name=template.name,
        description=template.description,
        trigger_type=template.trigger_type,
        trigger_config=template.trigger_config,
        steps=template.steps,
    )

    result = await execute_automation(
        db,
        "user-sales",
        automation,
        trigger_payload=template.trigger_config["sample_payload"],
        idempotency_key="lead-wf-001",
    )
    assert result.run.status == "succeeded"
    assert len(result.run.step_outputs) == 4
    assert all(step["status"] == "succeeded" for step in result.run.step_outputs)

    leads = await db.list("leads", "user-sales")
    assert len(leads) == 1
    lead = leads[0]
    assert lead["email"] == "maya.patel@northstarcloud.io"
    assert lead["tier"] == "hot"
    assert lead["score"] >= 75.0
    assert lead["status"] == "qualified"
    assert "research" in lead["metadata"]
    assert "summary" in lead["metadata"]

    approvals = await db.list("approvals", "user-sales")
    assert len(approvals) == 1
    approval = approvals[0]
    assert approval["status"] == "pending"
    assert approval["tool_name"] == "send_outreach_email"
    assert approval["tool_args"]["to"] == "maya.patel@northstarcloud.io"
    assert approval["paused_state"]["lead_id"] == lead["id"]
    assert approval["paused_state"]["workflow_run_id"] == result.run.id


@pytest.mark.asyncio
async def test_score_lead_uses_structured_llm_when_configured() -> None:
    db = InMemoryDatabase()
    lead_row = await db.insert(
        "leads",
        "user-1",
        {
            "name": "Alex Rivera",
            "email": "alex@orbital.dev",
            "company": "Orbital Dev",
            "role": "CTO",
            "source": "demo",
            "notes": "Urgent enterprise pilot with active budget.",
            "status": "new",
        },
    )

    research_json = json.dumps(
        {
            "company_name": "Orbital Dev",
            "domain": "orbital.dev",
            "industry": "Developer Tools",
            "estimated_size": "Mid-Market (150 employees)",
            "summary": "Orbital Dev builds cloud developer workflows and needs reliable AI agents.",
            "pain_points": ["Agent reliability and HITL safety"],
            "buying_signals": ["CTO engaged", "Active Q2 budget"],
        }
    )
    qual_json = json.dumps(
        {
            "score": 91.5,
            "tier": "hot",
            "summary": "High-intent CTO evaluating an enterprise pilot.",
            "reasons": ["Executive sponsor", "Urgent timeline", "Verified budget"],
            "recommended_action": "Schedule executive technical briefing.",
            "outreach_subject": "Orbital Dev x AgentForge pilot plan",
            "outreach_body": "Hi Alex, here is a proposed pilot outline for Orbital Dev.",
        }
    )
    fake_client = LLMClient({ModelTier.SMALL: FakeStructuredProvider([research_json, qual_json])})

    scored = await score_lead(db, "user-1", lead_row["id"], llm_client=fake_client)
    assert scored.score == 91.5
    assert scored.tier == "hot"
    assert scored.recommended_action == "Schedule executive technical briefing."

    updated = await db.get("leads", "user-1", lead_row["id"])
    assert updated is not None
    assert updated["status"] == "qualified"
    assert updated["metadata"]["scoring_mode"] == "llm"
    assert updated["metadata"]["summary"] == "High-intent CTO evaluating an enterprise pilot."
