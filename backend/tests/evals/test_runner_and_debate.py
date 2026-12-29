"""Tests for eval runner persistence, regression checks, trends, and debate engine."""

from __future__ import annotations

import asyncio
import json

import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import (
    DebateRequest,
    EvalCase,
    EvalRunRequest,
    LLMRequest,
    LLMResponse,
    ModelTier,
    TokenUsage,
)
from app.evals.debate import run_debate
from app.evals.runner import get_eval_run, get_eval_trends, list_eval_runs, run_evaluation
from app.llm.base import LLMClient, LLMProvider


class _ScriptedProvider(LLMProvider):
    def __init__(self, name: str, tier: ModelTier, *, configured: bool, queue: list[str] | None = None) -> None:
        self.provider_name = name
        self.tier = tier
        self.default_model = f"scripted-{tier.value}"
        self._configured = configured
        self._queue = list(queue or [])

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        _ = request
        text = self._queue.pop(0) if self._queue else "{}"
        return LLMResponse(
            content=text,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
            cost_usd=0.0002,
            latency_ms=10.0,
        )


def _offline_client() -> LLMClient:
    return LLMClient(
        {
            ModelTier.SMALL: _ScriptedProvider("groq", ModelTier.SMALL, configured=False),
            ModelTier.MID: _ScriptedProvider("nvidia_nim", ModelTier.MID, configured=False),
            ModelTier.LARGE: _ScriptedProvider("anthropic", ModelTier.LARGE, configured=False),
        }
    )


async def test_runner_persists_runs_and_enforces_user_isolation() -> None:
    """Evaluation runs persist to `eval_runs` and stay isolated per `user_id`."""
    db = InMemoryDatabase()
    client = _offline_client()

    run = await run_evaluation(
        EvalRunRequest(dataset_name="rag_grounding", model_tier=ModelTier.SMALL, pass_threshold=0.5),
        user_id="user-a",
        use_refiner=False,
        db=db,
        llm_client=client,
    )

    assert run.user_id == "user-a"
    assert run.dataset_name == "rag_grounding"
    assert run.case_count == 5
    assert run.summary["regression_detected"] is False
    assert run.summary["previous_run_id"] is None
    assert run.summary["scoring_mode"] == "lexical_fallback"

    fetched_owner = await get_eval_run(run_id=run.id, user_id="user-a", db=db)
    fetched_other = await get_eval_run(run_id=run.id, user_id="user-b", db=db)
    assert fetched_owner is not None
    assert fetched_owner.id == run.id
    assert fetched_other is None

    listing_other = await list_eval_runs(user_id="user-b", db=db)
    assert listing_other.total == 0


async def test_runner_regression_detection_true_and_false() -> None:
    """Regression flag triggers strictly when overall drops beyond threshold vs previous run."""
    db = InMemoryDatabase()
    client = _offline_client()
    cases = [
        EvalCase(
            id="c1",
            input="Which HTTP codes are retryable?",
            expected_output="Status codes 408, 429, 500, 502, 503, and 504 are retryable.",
            context="Retryable codes are 408, 429, 500, 502, 503, and 504.",
        )
    ]

    async def good_gen(_q: str, _c: str | None) -> str:
        return "Status codes 408, 429, 500, 502, 503, and 504 are retryable."

    async def bad_gen(_q: str, _c: str | None) -> str:
        return "Unrelated weather forecast for tomorrow morning."

    # Baseline run: no previous run -> regression_detected=False
    run1 = await run_evaluation(
        EvalRunRequest(dataset_name="custom_reg", model_tier=ModelTier.SMALL, cases=cases),
        user_id="user-1",
        regression_threshold=0.05,
        db=db,
        llm_client=client,
        answer_generator=good_gen,
    )
    assert run1.summary["regression_detected"] is False
    assert run1.scores.overall > 0.8

    await asyncio.sleep(0.02)

    # Second good run: no drop -> regression_detected=False
    run2 = await run_evaluation(
        EvalRunRequest(dataset_name="custom_reg", model_tier=ModelTier.SMALL, cases=cases),
        user_id="user-1",
        regression_threshold=0.05,
        db=db,
        llm_client=client,
        answer_generator=good_gen,
    )
    assert run2.summary["regression_detected"] is False
    assert run2.summary["previous_run_id"] == run1.id
    assert run2.summary["regression_delta"] == 0.0

    await asyncio.sleep(0.02)

    # Third bad run: sharp drop > 0.05 -> regression_detected=True
    run3 = await run_evaluation(
        EvalRunRequest(dataset_name="custom_reg", model_tier=ModelTier.SMALL, cases=cases),
        user_id="user-1",
        regression_threshold=0.05,
        db=db,
        llm_client=client,
        answer_generator=bad_gen,
    )
    assert run3.summary["regression_detected"] is True
    assert run3.summary["previous_run_id"] == run2.id
    assert run3.summary["regression_delta"] < -0.5

    # Trend history returns chronological ascending points
    trends = await get_eval_trends(user_id="user-1", dataset_name="custom_reg", limit=10, db=db)
    assert [p.run_id for p in trends] == [run1.id, run2.id, run3.id]
    assert trends[0].overall > trends[-1].overall


async def test_runner_with_refiner_populates_case_details() -> None:
    """Enabling refiner persists critique points, initial draft, and score delta in summary."""
    db = InMemoryDatabase()
    client = _offline_client()

    run = await run_evaluation(
        EvalRunRequest(dataset_name="agentforge_core", model_tier=ModelTier.SMALL),
        user_id="user-refine",
        use_refiner=True,
        db=db,
        llm_client=client,
    )

    assert run.summary["refiner_enabled"] is True
    assert run.summary["mean_score_delta"] >= 0.0
    details = run.summary["case_details"]
    assert "core-01" in details
    core01 = details["core-01"]
    assert core01["refiner_applied"] is True
    assert core01["initial_draft"]
    assert core01["critique_points"]
    assert core01["revised_answer"]


async def test_debate_offline_multi_round_and_verdict() -> None:
    """Offline debate runs requested rounds (1..5) and produces a valid `DebateVerdict`."""
    client = _offline_client()
    response = await run_debate(
        DebateRequest(
            topic="Should teams adopt multi-agent systems over single-prompt chains?",
            rounds=3,
            debater_tier=ModelTier.SMALL,
            judge_tier=ModelTier.MID,
            context="Production latency budget is under 3 seconds.",
        ),
        llm_client=client,
    )

    assert len(response.rounds) == 3
    assert [r.round_number for r in response.rounds] == [1, 2, 3]
    for rnd in response.rounds:
        assert rnd.proponent_argument.strip()
        assert rnd.opponent_argument.strip()
        assert rnd.synthesis_note.strip()
    assert response.verdict.winner in {"proponent", "opponent", "draw"}
    assert 0.0 <= response.verdict.confidence <= 1.0
    assert response.verdict.summary.startswith("[offline_fallback]")
    assert len(response.verdict.key_strengths) >= 1
    assert len(response.verdict.unresolved_risks) >= 1


async def test_debate_with_mocked_llm_structured_outputs() -> None:
    """Configured providers execute structured debater turns, synthesis, and verdict."""
    small_queue = [
        json.dumps({"argument": "Pro opening with eval metrics.", "key_claim": "Measurable gains"}),
        json.dumps({"argument": "Con rebuttal citing latency cost.", "key_claim": "Latency overhead"}),
        json.dumps({"argument": "Pro rebuttal proposing routing.", "key_claim": "Tiered routing"}),
        json.dumps({"argument": "Con closing demanding pilot data.", "key_claim": "Need pilot"}),
    ]
    mid_queue = [
        json.dumps({"synthesis_note": "Round 1 trades accuracy for latency."}),
        json.dumps({"synthesis_note": "Round 2 narrows debate to tiered routing pilots."}),
        json.dumps(
            {
                "winner": "proponent",
                "confidence": 0.81,
                "summary": "Proponent addressed latency concerns with concrete tiered routing.",
                "key_strengths": ["Quantified eval gates", "Practical small-tier routing"],
                "unresolved_risks": ["Cold-start tail latency"],
            }
        ),
    ]
    client = LLMClient(
        {
            ModelTier.SMALL: _ScriptedProvider("groq", ModelTier.SMALL, configured=True, queue=small_queue),
            ModelTier.MID: _ScriptedProvider("nvidia_nim", ModelTier.MID, configured=True, queue=mid_queue),
            ModelTier.LARGE: _ScriptedProvider("anthropic", ModelTier.LARGE, configured=False),
        }
    )

    response = await run_debate(
        DebateRequest(topic="Tiered LLM routing for enterprise agents", rounds=2),
        llm_client=client,
    )

    assert len(response.rounds) == 2
    assert response.rounds[0].proponent_argument == "Pro opening with eval metrics."
    assert response.rounds[1].opponent_argument == "Con closing demanding pilot data."
    assert response.verdict.winner == "proponent"
    assert response.verdict.confidence == 0.81
    assert response.usage.total_tokens == 50 * 7
    assert response.cost_usd > 0.0
