"""Evaluation harness and multi-agent debate domain package.

Exports the combined FastAPI `router` mounting both `/api/evals` and
`/api/debate`, plus reusable helpers for datasets, judging, critique-revise
refinement, evaluation runs, trend analytics, and debates.
"""

from app.evals.datasets import DatasetNotFoundError, get_dataset, list_datasets, resolve_case_difficulty
from app.evals.debate import run_debate
from app.evals.judge import JudgeEvaluation, JudgeResult, evaluate_response
from app.evals.refiner import RefinementResult, run_refine_loop
from app.evals.router import debate_router, evals_router, router
from app.evals.runner import (
    DEFAULT_REGRESSION_THRESHOLD,
    check_regression,
    get_eval_run,
    get_eval_trends,
    list_eval_runs,
    run_evaluation,
)

__all__ = [
    "DEFAULT_REGRESSION_THRESHOLD",
    "DatasetNotFoundError",
    "JudgeEvaluation",
    "JudgeResult",
    "RefinementResult",
    "check_regression",
    "debate_router",
    "evals_router",
    "evaluate_response",
    "get_dataset",
    "get_eval_run",
    "get_eval_trends",
    "list_datasets",
    "list_eval_runs",
    "resolve_case_difficulty",
    "router",
    "run_debate",
    "run_evaluation",
    "run_refine_loop",
]
