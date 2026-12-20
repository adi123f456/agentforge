"""FastAPI routers exposing `/api/evals` and `/api/debate` endpoints.

Implements every route defined in `docs/API.md` for automated evaluations
(datasets, run trigger with optional Generate -> Critique -> Revise loop, run
history, run lookup, and trend points) and multi-agent debates.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import Field

from app.core.auth import get_current_user
from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    DebateRequest,
    DebateResponse,
    EvalDataset,
    EvalRunRequest,
    EvalRunResponse,
    EvalTrendPoint,
    PaginatedResponse,
    UserProfile,
)
from app.evals.datasets import DatasetNotFoundError, list_datasets
from app.evals.debate import run_debate
from app.evals.runner import (
    DEFAULT_REGRESSION_THRESHOLD,
    get_eval_run,
    get_eval_trends,
    list_eval_runs,
    run_evaluation,
)
from app.llm.base import LLMClient, get_llm_client


class EvalRunTriggerRequest(EvalRunRequest):
    """Backward-compatible extension of `EvalRunRequest` with refiner and regression flags."""

    use_refiner: bool = Field(
        default=False,
        description="Enable Generate -> Critique -> Revise self-improvement loop before scoring.",
    )
    regression_threshold: float = Field(
        default=DEFAULT_REGRESSION_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Maximum allowed mean overall score drop vs previous run before flagging regression.",
    )


evals_router = APIRouter(prefix="/api/evals", tags=["evals"])
debate_router = APIRouter(prefix="/api/debate", tags=["debate"])


@evals_router.get("/datasets", response_model=list[EvalDataset])
async def get_eval_datasets(
    _: UserProfile = Depends(get_current_user),
) -> list[EvalDataset]:
    """Return all built-in Pydantic-validated evaluation datasets."""
    return list_datasets()


@evals_router.post("/run", response_model=EvalRunResponse)
async def trigger_eval_run(
    payload: EvalRunTriggerRequest,
    refine: bool = Query(
        default=False,
        description="Optional query alias to enable Generate -> Critique -> Revise.",
    ),
    regression_threshold: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional query override for the regression detection threshold.",
    ),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
) -> EvalRunResponse:
    """Execute an evaluation dataset run, score with judge, check regressions, and persist."""
    effective_refine = payload.use_refiner or refine
    effective_threshold = (
        regression_threshold if regression_threshold is not None else payload.regression_threshold
    )
    try:
        return await run_evaluation(
            payload,
            user_id=current_user.id,
            use_refiner=effective_refine,
            regression_threshold=effective_threshold,
            db=db,
            llm_client=llm_client,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "dataset_not_found", "message": str(exc)},
        ) from exc


@evals_router.get("/runs", response_model=PaginatedResponse[EvalRunResponse])
async def get_eval_runs(
    dataset_name: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> PaginatedResponse[EvalRunResponse]:
    """List paginated evaluation runs owned by the authenticated user."""
    return await list_eval_runs(
        user_id=current_user.id,
        dataset_name=dataset_name,
        limit=limit,
        offset=offset,
        db=db,
    )


@evals_router.get("/runs/{run_id}", response_model=EvalRunResponse)
async def get_eval_run_detail(
    run_id: str,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> EvalRunResponse:
    """Fetch a single evaluation run owned by the authenticated user."""
    run = await get_eval_run(run_id=run_id, user_id=current_user.id, db=db)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "eval_run_not_found", "message": f"Eval run {run_id!r} not found."},
        )
    return run


@evals_router.get("/trends", response_model=list[EvalTrendPoint])
async def get_eval_trend_points(
    dataset_name: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> list[EvalTrendPoint]:
    """Return chronological score trends across prior evaluation runs."""
    return await get_eval_trends(
        user_id=current_user.id,
        dataset_name=dataset_name,
        limit=limit,
        db=db,
    )


@debate_router.post("/run", response_model=DebateResponse)
async def trigger_debate_run(
    payload: DebateRequest,
    _: UserProfile = Depends(get_current_user),
    llm_client: LLMClient = Depends(get_llm_client),
) -> DebateResponse:
    """Execute a multi-round proponent vs. opponent debate and return the judge verdict."""
    return await run_debate(payload, llm_client=llm_client)


router = APIRouter()
router.include_router(evals_router)
router.include_router(debate_router)
