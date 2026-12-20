"""FastAPI routers for AgentForge automations, webhooks, and leads.

Implements all endpoints declared in ``docs/API.md`` under:
- ``/api/automations`` (CRUD, lead workflow template, cron validator, manual
  trigger, HMAC-verified webhook trigger, and run history)
- ``/api/leads`` (create, paginated list, AI qualification scoring)

All user-owned endpoints enforce ``Depends(get_current_user)`` and scope
database operations by ``current_user.id``.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from app.automations.leads import (
    LeadNotFoundError,
    build_lead_workflow_request,
    create_lead,
    list_leads,
    score_lead,
)
from app.automations.scheduler import CronValidationError, describe_cron, preview_next_runs
from app.automations.security import (
    SIGNATURE_HEADER,
    resolve_webhook_secret,
    verify_webhook_signature,
)
from app.automations.workflow import (
    WorkflowValidationError,
    build_execution_order,
    execute_automation,
    normalize_trigger_type,
    validate_trigger_config,
)
from app.core.auth import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import DatabaseBackend, DuplicateRecordError, get_db
from app.core.schemas import (
    AutomationCreateRequest,
    AutomationRecord,
    AutomationRunRecord,
    LeadRecord,
    LeadScoreResult,
    PaginatedResponse,
    UserProfile,
    WebhookPayload,
    WorkflowDefinition,
)

automations_router = APIRouter(prefix="/api/automations", tags=["automations"])
leads_router = APIRouter(prefix="/api/leads", tags=["leads"])

# Lightweight single-process map from automation_id -> owner user_id so
# HMAC-authenticated webhook callbacks work without requiring a Bearer token
# or exposing cross-tenant lookup endpoints.
_AUTOMATION_OWNERS: dict[str, str] = {}


def register_automation_owner(automation_id: str, user_id: str) -> None:
    """Record the owning user for an automation ID to support secret-based webhooks."""
    _AUTOMATION_OWNERS[str(automation_id)] = str(user_id)


def _api_error(status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "details": details or {}},
    )


def _sanitize_automation(row: dict[str, Any]) -> AutomationRecord:
    """Redact stored webhook secrets before returning automation records over HTTP."""
    record = AutomationRecord.model_validate(row)
    has_secret = bool(record.webhook_secret)
    cfg = dict(record.trigger_config)
    cfg["has_webhook_secret"] = has_secret or bool(cfg.get("secret_env"))
    return record.model_copy(update={"webhook_secret": None, "trigger_config": cfg})


class CronValidateRequest(BaseModel):
    """Request body for validating and previewing a cron expression."""

    expression: str = Field(min_length=1)
    count: int = Field(default=5, ge=1, le=20)


class CronValidateResponse(BaseModel):
    """Validation status, description, and upcoming UTC run timestamps."""

    valid: bool
    expression: str
    description: str | None = None
    next_runs: list[str] = Field(default_factory=list)
    error: str | None = None


class LeadCreateInput(BaseModel):
    """Lead creation payload mirroring ``LeadRecord`` with optional server-filled fields."""

    id: str | None = None
    user_id: str | None = None
    name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    company: str = ""
    role: str = ""
    source: str = "manual"
    notes: str = ""
    status: Literal["new", "qualified", "contacted", "converted", "disqualified"] = "new"
    score: float | None = Field(default=None, ge=0.0, le=100.0)
    tier: Literal["hot", "warm", "cold"] | None = None
    score_reasons: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        return token or None
    return None


@automations_router.get(
    "/templates/lead-qualification",
    response_model=AutomationCreateRequest,
    summary="Get the pre-built Lead Research & HITL Outreach workflow template",
)
async def get_lead_workflow_template(
    current_user: UserProfile = Depends(get_current_user),
) -> AutomationCreateRequest:
    _ = current_user
    return build_lead_workflow_request()


@automations_router.post(
    "/cron/validate",
    response_model=CronValidateResponse,
    summary="Validate a cron expression and preview upcoming UTC run times",
)
async def validate_cron_endpoint(
    payload: CronValidateRequest,
    current_user: UserProfile = Depends(get_current_user),
) -> CronValidateResponse:
    _ = current_user
    try:
        runs = preview_next_runs(payload.expression, count=payload.count)
        return CronValidateResponse(
            valid=True,
            expression=payload.expression.strip(),
            description=describe_cron(payload.expression),
            next_runs=[r.isoformat() for r in runs],
        )
    except CronValidationError as exc:
        return CronValidateResponse(
            valid=False,
            expression=payload.expression.strip(),
            error=str(exc),
        )


@automations_router.post(
    "",
    response_model=AutomationRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new automation workflow",
)
async def create_automation(
    payload: AutomationCreateRequest,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> AutomationRecord:
    try:
        canonical_trigger, _ = normalize_trigger_type(payload.trigger_type, payload.trigger_config)
        trigger_config = validate_trigger_config(canonical_trigger, payload.trigger_config)
        build_execution_order(WorkflowDefinition(steps=payload.steps))
    except WorkflowValidationError as exc:
        raise _api_error(status.HTTP_400_BAD_REQUEST, "invalid_workflow", str(exc)) from exc

    record = AutomationRecord(
        user_id=current_user.id,
        name=payload.name.strip(),
        description=payload.description,
        trigger_type=canonical_trigger,
        trigger_config=trigger_config,
        steps=payload.steps,
        is_active=payload.is_active,
        webhook_secret=payload.webhook_secret.strip() if payload.webhook_secret else None,
    )
    stored = await db.insert("automations", current_user.id, record.model_dump(mode="json"))
    register_automation_owner(stored["id"], current_user.id)
    return _sanitize_automation(stored)


@automations_router.get(
    "",
    response_model=PaginatedResponse[AutomationRecord],
    summary="List automations owned by the current user",
)
async def list_automations(
    is_active: bool | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> PaginatedResponse[AutomationRecord]:
    filters = {"is_active": is_active} if is_active is not None else None
    all_rows = await db.list("automations", current_user.id, filters=filters, limit=1000, offset=0)
    total = len(all_rows)
    page = all_rows[offset : offset + limit]
    items = [_sanitize_automation(row) for row in page]
    for row in page:
        register_automation_owner(row["id"], current_user.id)
    return PaginatedResponse(items=items, total=total, limit=limit, offset=offset)


@automations_router.post(
    "/webhook/{automation_id}",
    response_model=AutomationRunRecord,
    summary="Trigger an automation via HMAC-signed webhook or authenticated user",
)
async def webhook_trigger_automation(
    automation_id: str,
    request: Request,
    response: Response,
    x_webhook_signature: str | None = Header(default=None, alias=SIGNATURE_HEADER),
    x_webhook_user_id: str | None = Header(default=None, alias="X-Webhook-User-Id"),
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    user_id_query: str | None = Query(default=None, alias="user_id"),
    db: DatabaseBackend = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AutomationRunRecord:
    raw_body = await request.body()
    bearer_token = _extract_bearer_token(request)

    owner_id: str | None = None
    authenticated_user: UserProfile | None = None

    if bearer_token:
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=bearer_token)
        authenticated_user = await get_current_user(credentials=credentials, settings=settings)
        owner_id = authenticated_user.id
    elif x_webhook_user_id:
        owner_id = x_webhook_user_id.strip()
    elif user_id_query:
        owner_id = user_id_query.strip()
    elif automation_id in _AUTOMATION_OWNERS:
        owner_id = _AUTOMATION_OWNERS[automation_id]
    elif settings.is_dev_auth_bypass_active:
        owner_id = settings.DEV_USER_ID

    if not owner_id:
        raise _api_error(
            status.HTTP_401_UNAUTHORIZED,
            "unauthorized",
            "Webhook requires a valid X-Webhook-Signature or Bearer token.",
        )

    raw_automation = await db.get("automations", owner_id, automation_id)
    if raw_automation is None:
        if authenticated_user is None and not x_webhook_signature:
            raise _api_error(
                status.HTTP_401_UNAUTHORIZED,
                "unauthorized",
                "Webhook authentication required.",
            )
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "not_found",
            f"Automation {automation_id!r} not found.",
        )

    secret = resolve_webhook_secret(raw_automation)
    if authenticated_user is not None:
        # Authenticated owners can call the endpoint directly, but if a signature
        # header IS supplied it must still pass constant-time verification.
        if x_webhook_signature is not None:
            if not verify_webhook_signature(raw_body, x_webhook_signature, secret):
                raise _api_error(
                    status.HTTP_401_UNAUTHORIZED,
                    "invalid_signature",
                    "Invalid webhook HMAC-SHA256 signature.",
                )
    else:
        if secret:
            if not verify_webhook_signature(raw_body, x_webhook_signature, secret):
                raise _api_error(
                    status.HTTP_401_UNAUTHORIZED,
                    "invalid_signature",
                    f"Missing or invalid {SIGNATURE_HEADER} header.",
                )
        elif not settings.is_dev_auth_bypass_active:
            raise _api_error(
                status.HTTP_401_UNAUTHORIZED,
                "unauthorized",
                "No webhook secret configured; Bearer authentication required.",
            )

    try:
        parsed_json = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
        payload = WebhookPayload.model_validate(parsed_json)
    except Exception as exc:
        raise _api_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_payload",
            f"Invalid webhook JSON payload: {exc}",
        ) from exc

    automation = AutomationRecord.model_validate(raw_automation)
    if not automation.is_active:
        raise _api_error(
            status.HTTP_409_CONFLICT,
            "automation_inactive",
            f"Automation {automation_id!r} is paused/inactive.",
        )

    effective_key = payload.idempotency_key or idempotency_key_header
    try:
        result = await execute_automation(
            db,
            owner_id,
            automation,
            trigger_payload=payload.model_dump(mode="json"),
            idempotency_key=effective_key,
        )
    except DuplicateRecordError as exc:
        raise _api_error(
            status.HTTP_409_CONFLICT,
            "duplicate_idempotency_key",
            "Idempotency key already used by another execution.",
        ) from exc

    if result.replayed:
        response.headers["X-Idempotency-Replayed"] = "true"
    return result.run


@automations_router.get(
    "/{automation_id}",
    response_model=AutomationRecord,
    summary="Get a single automation workflow by ID",
)
async def get_automation(
    automation_id: str,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> AutomationRecord:
    row = await db.get("automations", current_user.id, automation_id)
    if row is None:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "not_found",
            f"Automation {automation_id!r} not found.",
        )
    register_automation_owner(automation_id, current_user.id)
    return _sanitize_automation(row)


@automations_router.delete(
    "/{automation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an automation workflow",
)
async def delete_automation(
    automation_id: str,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> Response:
    deleted = await db.delete("automations", current_user.id, automation_id)
    if not deleted:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "not_found",
            f"Automation {automation_id!r} not found.",
        )
    _AUTOMATION_OWNERS.pop(automation_id, None)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@automations_router.post(
    "/{automation_id}/trigger",
    response_model=AutomationRunRecord,
    summary="Manually trigger an automation workflow with optional idempotency key",
)
async def trigger_automation(
    automation_id: str,
    payload: WebhookPayload,
    response: Response,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> AutomationRunRecord:
    row = await db.get("automations", current_user.id, automation_id)
    if row is None:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "not_found",
            f"Automation {automation_id!r} not found.",
        )

    automation = AutomationRecord.model_validate(row)
    if not automation.is_active:
        raise _api_error(
            status.HTTP_409_CONFLICT,
            "automation_inactive",
            f"Automation {automation_id!r} is paused/inactive.",
        )

    effective_key = payload.idempotency_key or idempotency_key_header
    try:
        result = await execute_automation(
            db,
            current_user.id,
            automation,
            trigger_payload=payload.model_dump(mode="json"),
            idempotency_key=effective_key,
        )
    except DuplicateRecordError as exc:
        raise _api_error(
            status.HTTP_409_CONFLICT,
            "duplicate_idempotency_key",
            "Idempotency key already used by another execution.",
        ) from exc

    if result.replayed:
        response.headers["X-Idempotency-Replayed"] = "true"
    return result.run


@automations_router.get(
    "/{automation_id}/runs",
    response_model=PaginatedResponse[AutomationRunRecord],
    summary="List execution run history for an automation",
)
async def list_automation_runs(
    automation_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> PaginatedResponse[AutomationRunRecord]:
    row = await db.get("automations", current_user.id, automation_id)
    if row is None:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "not_found",
            f"Automation {automation_id!r} not found.",
        )

    all_runs = await db.list(
        "automation_runs",
        current_user.id,
        filters={"automation_id": automation_id},
        limit=1000,
        offset=0,
    )
    total = len(all_runs)
    page = all_runs[offset : offset + limit]
    return PaginatedResponse(
        items=[AutomationRunRecord.model_validate(item) for item in page],
        total=total,
        limit=limit,
        offset=offset,
    )


@leads_router.post(
    "",
    response_model=LeadRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new lead record scoped to the authenticated user",
)
async def create_lead_endpoint(
    payload: LeadCreateInput,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> LeadRecord:
    return await create_lead(db, current_user.id, payload.model_dump(exclude_none=True))


@leads_router.get(
    "",
    response_model=PaginatedResponse[LeadRecord],
    summary="List leads owned by the current user",
)
async def list_leads_endpoint(
    lead_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> PaginatedResponse[LeadRecord]:
    items, total = await list_leads(
        db,
        current_user.id,
        status=lead_status,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=items, total=total, limit=limit, offset=offset)


@leads_router.post(
    "/{lead_id}/score",
    response_model=LeadScoreResult,
    summary="Score and qualify a lead with structured LLM output (or deterministic fallback)",
)
async def score_lead_endpoint(
    lead_id: str,
    current_user: UserProfile = Depends(get_current_user),
    db: DatabaseBackend = Depends(get_db),
) -> LeadScoreResult:
    try:
        return await score_lead(db, current_user.id, lead_id)
    except LeadNotFoundError as exc:
        raise _api_error(status.HTTP_404_NOT_FOUND, "not_found", str(exc)) from exc


router = APIRouter()
router.include_router(automations_router)
router.include_router(leads_router)
