"""Evaluation dataset runner, persistence, trend computation, and regression checks.

Executes built-in or inline `EvalCase` lists, optionally applies the
Generate -> Critique -> Revise self-improvement loop, evaluates every output via
the LLM-as-judge (or lexical fallback), flags score regressions relative to the
previous run on the same dataset, and persists results to `eval_runs`.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    EvalCaseResult,
    EvalRunRequest,
    EvalRunResponse,
    EvalScores,
    EvalTrendPoint,
    ModelTier,
    PaginatedResponse,
    TokenUsage,
)
from app.evals.datasets import get_dataset, resolve_case_difficulty
from app.evals.judge import compute_overall_score, evaluate_response
from app.evals.refiner import AnswerGenerator, generate_initial_draft, run_refine_loop
from app.llm.base import LLMClient, get_llm_client

EVAL_RUNS_TABLE = "eval_runs"
DEFAULT_REGRESSION_THRESHOLD = 0.05


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _aggregate_scores(results: list[EvalCaseResult]) -> EvalScores:
    if not results:
        return EvalScores()
    correctness = _mean([r.scores.correctness for r in results])
    groundedness = _mean([r.scores.groundedness for r in results])
    relevance = _mean([r.scores.relevance for r in results])
    overall = compute_overall_score(correctness, groundedness, relevance)
    return EvalScores(
        correctness=correctness,
        groundedness=groundedness,
        relevance=relevance,
        overall=overall,
    )


def _resolve_judge_tier(model_tier: ModelTier) -> ModelTier:
    if model_tier == ModelTier.SMALL:
        return ModelTier.MID
    return model_tier


async def check_regression(
    *,
    db: DatabaseBackend,
    user_id: str,
    dataset_name: str,
    current_overall: float,
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> dict[str, Any]:
    """Compare the current run's overall score against the latest prior run on the dataset."""
    previous_rows = await db.list(
        EVAL_RUNS_TABLE,
        user_id,
        filters={"dataset_name": dataset_name},
        limit=1,
        offset=0,
        order_by="created_at",
        descending=True,
    )
    if not previous_rows:
        return {
            "regression_detected": False,
            "regression_delta": None,
            "regression_threshold": threshold,
            "previous_run_id": None,
            "previous_overall": None,
        }

    prev_row = previous_rows[0]
    prev_scores = prev_row.get("scores") or {}
    prev_overall = float(prev_scores.get("overall", 0.0))
    delta = round(current_overall - prev_overall, 4)
    # Flag regression strictly when overall score drops more than threshold.
    regression_detected = (prev_overall - current_overall) > threshold

    return {
        "regression_detected": regression_detected,
        "regression_delta": delta,
        "regression_threshold": threshold,
        "previous_run_id": str(prev_row.get("id") or ""),
        "previous_overall": round(prev_overall, 4),
    }


async def run_evaluation(
    request: EvalRunRequest,
    *,
    user_id: str,
    use_refiner: bool = False,
    regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
    db: DatabaseBackend | None = None,
    llm_client: LLMClient | None = None,
    answer_generator: AnswerGenerator | None = None,
) -> EvalRunResponse:
    """Execute an evaluation run, check regressions, and persist to `eval_runs`."""
    store = db or get_db()
    client = llm_client or get_llm_client()
    judge_tier = _resolve_judge_tier(request.model_tier)

    if request.cases is not None:
        cases = request.cases
    else:
        dataset = get_dataset(request.dataset_name)
        cases = dataset.cases

    case_results: list[EvalCaseResult] = []
    case_details: dict[str, dict[str, Any]] = {}
    scoring_modes: set[str] = set()
    completeness_values: list[float] = []
    score_deltas: list[float] = []
    total_usage = TokenUsage()
    total_cost_usd = 0.0
    total_latency_ms = 0.0

    for case in cases:
        case_start = time.perf_counter()
        difficulty = resolve_case_difficulty(case)

        if use_refiner:
            refined = await run_refine_loop(
                question=case.input,
                expected_output=case.expected_output,
                context=case.context,
                generator_tier=request.model_tier,
                judge_tier=judge_tier,
                llm_client=client,
                answer_generator=answer_generator,
            )
            actual_output = refined.revised_answer
            scores = refined.revised_scores
            rationale = refined.revised_rationale
            completeness = refined.revised_completeness
            mode = refined.scoring_mode
            case_latency_ms = refined.latency_ms or round((time.perf_counter() - case_start) * 1000.0, 2)
            total_usage = TokenUsage(
                prompt_tokens=total_usage.prompt_tokens + refined.usage.prompt_tokens,
                completion_tokens=total_usage.completion_tokens + refined.usage.completion_tokens,
                total_tokens=total_usage.total_tokens + refined.usage.total_tokens,
            )
            total_cost_usd += refined.cost_usd
            score_deltas.append(refined.score_delta)
            case_details[case.id] = {
                "difficulty": difficulty,
                "tags": case.tags,
                "completeness": completeness,
                "scoring_mode": mode,
                "refiner_applied": True,
                "initial_draft": refined.initial_draft,
                "critique_points": refined.critique_points,
                "revised_answer": refined.revised_answer,
                "initial_overall": refined.initial_scores.overall,
                "score_delta": refined.score_delta,
                "context": case.context,
            }
        else:
            if answer_generator is not None:
                actual_output = (await answer_generator(case.input, case.context)).strip()
                gen_usage = TokenUsage()
                gen_cost = 0.0
            else:
                actual_output, gen_usage, gen_cost, _, _ = await generate_initial_draft(
                    question=case.input,
                    context=case.context,
                    tier=request.model_tier,
                    llm_client=client,
                    partial_offline=False,
                )
            judge = await evaluate_response(
                question=case.input,
                expected_output=case.expected_output,
                actual_output=actual_output,
                context=case.context,
                tier=judge_tier,
                llm_client=client,
            )
            scores = judge.scores
            rationale = judge.rationale
            completeness = judge.completeness
            mode = judge.scoring_mode
            case_latency_ms = round((time.perf_counter() - case_start) * 1000.0, 2)
            total_usage = TokenUsage(
                prompt_tokens=total_usage.prompt_tokens + gen_usage.prompt_tokens + judge.usage.prompt_tokens,
                completion_tokens=(
                    total_usage.completion_tokens
                    + gen_usage.completion_tokens
                    + judge.usage.completion_tokens
                ),
                total_tokens=total_usage.total_tokens + gen_usage.total_tokens + judge.usage.total_tokens,
            )
            total_cost_usd += gen_cost + judge.cost_usd
            case_details[case.id] = {
                "difficulty": difficulty,
                "tags": case.tags,
                "completeness": completeness,
                "scoring_mode": mode,
                "refiner_applied": False,
                "context": case.context,
            }

        scoring_modes.add(mode)
        completeness_values.append(completeness)
        total_latency_ms += case_latency_ms
        passed = scores.overall >= request.pass_threshold

        case_results.append(
            EvalCaseResult(
                case_id=case.id,
                input=case.input,
                expected_output=case.expected_output,
                actual_output=actual_output,
                scores=scores,
                rationale=rationale,
                passed=passed,
                latency_ms=case_latency_ms,
            )
        )

    aggregate_scores = _aggregate_scores(case_results)
    passed_count = sum(1 for item in case_results if item.passed)
    failed_count = len(case_results) - passed_count
    pass_rate = round(passed_count / len(case_results), 4) if case_results else 0.0

    regression_info = await check_regression(
        db=store,
        user_id=user_id,
        dataset_name=request.dataset_name,
        current_overall=aggregate_scores.overall,
        threshold=regression_threshold,
    )

    if scoring_modes == {"llm"}:
        aggregate_mode: Literal["llm", "lexical_fallback", "mixed"] = "llm"
    elif not scoring_modes or scoring_modes == {"lexical_fallback"}:
        aggregate_mode = "lexical_fallback"
    else:
        aggregate_mode = "mixed"

    summary: dict[str, Any] = {
        **regression_info,
        "pass_threshold": request.pass_threshold,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_rate": pass_rate,
        "mean_completeness": _mean(completeness_values),
        "scoring_mode": aggregate_mode,
        "refiner_enabled": use_refiner,
        "mean_score_delta": _mean(score_deltas) if score_deltas else 0.0,
        "total_tokens": total_usage.total_tokens,
        "total_cost_usd": round(total_cost_usd, 8),
        "total_latency_ms": round(total_latency_ms, 2),
        "case_details": case_details,
    }

    run_record = EvalRunResponse(
        user_id=user_id,
        dataset_name=request.dataset_name,
        model_tier=request.model_tier,
        status="completed",
        case_count=len(case_results),
        scores=aggregate_scores,
        results=case_results,
        summary=summary,
    )

    stored = await store.insert(EVAL_RUNS_TABLE, user_id, run_record.model_dump(mode="json"))
    return EvalRunResponse.model_validate(stored)


async def list_eval_runs(
    *,
    user_id: str,
    dataset_name: str | None = None,
    limit: int = 20,
    offset: int = 0,
    db: DatabaseBackend | None = None,
) -> PaginatedResponse[EvalRunResponse]:
    """Return paginated evaluation run history scoped to `user_id`."""
    store = db or get_db()
    filters: dict[str, Any] | None = {"dataset_name": dataset_name} if dataset_name else None
    all_rows = await store.list(
        EVAL_RUNS_TABLE,
        user_id,
        filters=filters,
        limit=1000,
        offset=0,
        order_by="created_at",
        descending=True,
    )
    page_rows = all_rows[offset : offset + limit]
    items = [EvalRunResponse.model_validate(row) for row in page_rows]
    return PaginatedResponse[EvalRunResponse](
        items=items,
        total=len(all_rows),
        limit=limit,
        offset=offset,
    )


async def get_eval_run(
    *,
    run_id: str,
    user_id: str,
    db: DatabaseBackend | None = None,
) -> EvalRunResponse | None:
    """Fetch a single evaluation run owned by `user_id`."""
    store = db or get_db()
    row = await store.get(EVAL_RUNS_TABLE, user_id, run_id)
    if row is None:
        return None
    return EvalRunResponse.model_validate(row)


async def get_eval_trends(
    *,
    user_id: str,
    dataset_name: str | None = None,
    limit: int = 30,
    db: DatabaseBackend | None = None,
) -> list[EvalTrendPoint]:
    """Return chronological score trend points for plotting evaluation history."""
    store = db or get_db()
    filters: dict[str, Any] | None = {"dataset_name": dataset_name} if dataset_name else None
    rows = await store.list(
        EVAL_RUNS_TABLE,
        user_id,
        filters=filters,
        limit=limit,
        offset=0,
        order_by="created_at",
        descending=True,
    )
    # Reverse into chronological ascending order for trend charts.
    rows.reverse()
    points: list[EvalTrendPoint] = []
    for row in rows:
        parsed = EvalRunResponse.model_validate(row)
        points.append(
            EvalTrendPoint(
                run_id=parsed.id,
                dataset_name=parsed.dataset_name,
                model_tier=parsed.model_tier,
                overall=parsed.scores.overall,
                correctness=parsed.scores.correctness,
                groundedness=parsed.scores.groundedness,
                created_at=parsed.created_at,
            )
        )
    return points
