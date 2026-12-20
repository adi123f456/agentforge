"""Human-in-the-Loop (HITL) approval gate and resumable state manager.

Persists paused high-impact tool executions into the `approvals` table scoped
strictly by `user_id`. Enforces one-shot state transitions from `pending` to
`approved`, `rejected`, or `edited`, validates reviewer payloads, classifies
tool risk using the explicit `RISK_POLICIES` allowlist/policy dictionary, and
provides `load_resumable_state()` so agents can resume cleanly across server
restarts purely from persisted database state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    ApprovalActionRequest,
    ApprovalRecord,
    ApprovalStatus,
    PaginatedResponse,
    utc_now,
)

_TABLE = "approvals"
RiskLevel = Literal["low", "medium", "high", "critical"]

# Explicit policy allowlist mapping tool names to risk metadata. Unknown tools
# fail closed to `high` risk requiring explicit human approval.
RISK_POLICIES: dict[str, dict[str, Any]] = {
    "calculator": {
        "risk_level": "low",
        "requires_approval": False,
        "description": "Pure read-only mathematical evaluation.",
    },
    "rag_search": {
        "risk_level": "low",
        "requires_approval": False,
        "description": "Read-only hybrid document retrieval scoped to the user.",
    },
    "db_read": {
        "risk_level": "low",
        "requires_approval": False,
        "description": "Read-only allowlisted database query scoped to the user.",
    },
    "web_search": {
        "risk_level": "low",
        "requires_approval": False,
        "description": "Public read-only web lookup.",
    },
    "send_email_draft": {
        "risk_level": "high",
        "requires_approval": True,
        "description": "Prepares or dispatches outbound email communication.",
    },
    "send_email": {
        "risk_level": "high",
        "requires_approval": True,
        "description": "Sends external email messages that cannot be recalled.",
    },
    "http_post": {
        "risk_level": "medium",
        "requires_approval": True,
        "description": "Sends mutating HTTP request to an external endpoint.",
    },
    "publish_webhook": {
        "risk_level": "medium",
        "requires_approval": True,
        "description": "Emits an external webhook payload to downstream systems.",
    },
    "file_write": {
        "risk_level": "medium",
        "requires_approval": True,
        "description": "Modifies or creates persistent workspace files.",
    },
    "delete_record": {
        "risk_level": "critical",
        "requires_approval": True,
        "description": "Permanently removes persisted user data.",
    },
    "execute_sql": {
        "risk_level": "critical",
        "requires_approval": True,
        "description": "Executes arbitrary SQL against a database.",
    },
    "shell_exec": {
        "risk_level": "critical",
        "requires_approval": True,
        "description": "Executes shell commands on the host runtime.",
    },
    "update_billing": {
        "risk_level": "critical",
        "requires_approval": True,
        "description": "Alters payment, subscription, or billing state.",
    },
}

_HIGH_RISK_ARG_KEYWORDS = (
    "drop ",
    "truncate ",
    "delete from",
    "rm -rf",
    "overwrite",
)


class ApprovalNotFoundError(LookupError):
    """Raised when an approval record does not exist or belongs to another user."""


class InvalidApprovalTransitionError(ValueError):
    """Raised when attempting to transition an already resolved approval."""


class InvalidApprovalPayloadError(ValueError):
    """Raised when an approval action payload fails semantic validation."""


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _row_to_approval(row: dict[str, Any]) -> ApprovalRecord:
    raw_status = row.get("status", ApprovalStatus.PENDING.value)
    status = raw_status if isinstance(raw_status, ApprovalStatus) else ApprovalStatus(str(raw_status))
    created = _parse_datetime(row.get("created_at")) or utc_now()
    updated = _parse_datetime(row.get("updated_at")) or utc_now()
    return ApprovalRecord(
        id=str(row["id"]),
        user_id=str(row["user_id"]),
        conversation_id=row.get("conversation_id"),
        tool_name=str(row["tool_name"]),
        tool_args=dict(row.get("tool_args") or {}),
        reason=str(row.get("reason") or ""),
        status=status,
        paused_state=dict(row.get("paused_state") or {}),
        edited_args=dict(row["edited_args"]) if isinstance(row.get("edited_args"), dict) else None,
        reviewer_note=row.get("reviewer_note"),
        resolved_at=_parse_datetime(row.get("resolved_at")),
        created_at=created,
        updated_at=updated,
    )


def classify_tool_risk(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a tool invocation against `RISK_POLICIES` and argument heuristics."""
    normalized = tool_name.strip().lower()
    policy = RISK_POLICIES.get(normalized)

    if policy is None:
        result: dict[str, Any] = {
            "tool_name": tool_name,
            "risk_level": "high",
            "requires_approval": True,
            "description": "Unlisted tool fails closed and requires human approval.",
        }
    else:
        result = {
            "tool_name": tool_name,
            "risk_level": policy["risk_level"],
            "requires_approval": bool(policy["requires_approval"]),
            "description": policy["description"],
        }

    # Escalate when arguments contain destructive markers.
    if tool_args:
        serialized = str(tool_args).lower()
        if any(keyword in serialized for keyword in _HIGH_RISK_ARG_KEYWORDS):
            result["risk_level"] = "critical"
            result["requires_approval"] = True
            result["description"] = "Escalated due to potentially destructive argument pattern."

    return result


class HITLManager:
    """Persistence and state-machine controller for HITL approval records."""

    def __init__(self, db: DatabaseBackend | None = None) -> None:
        self._db = db

    @property
    def db(self) -> DatabaseBackend:
        return self._db if self._db is not None else get_db()

    async def create_approval(
        self,
        user_id: str,
        tool_name: str,
        tool_args: dict[str, Any],
        reason: str = "",
        paused_state: dict[str, Any] | None = None,
        risk_level: RiskLevel | None = None,
        *,
        conversation_id: str | None = None,
    ) -> ApprovalRecord:
        """Create and persist a new pending approval record for a risky tool call."""
        if not tool_name or not tool_name.strip():
            raise InvalidApprovalPayloadError("tool_name cannot be empty.")
        if not isinstance(tool_args, dict):
            raise InvalidApprovalPayloadError("tool_args must be a JSON object (dict).")
        if paused_state is not None and not isinstance(paused_state, dict):
            raise InvalidApprovalPayloadError("paused_state must be a JSON object (dict).")

        risk_info = classify_tool_risk(tool_name, tool_args)
        resolved_risk: RiskLevel = risk_level or risk_info["risk_level"]

        enriched_state = dict(paused_state or {})
        enriched_state.setdefault("risk_level", resolved_risk)
        enriched_state.setdefault("risk_policy", risk_info["description"])

        record = ApprovalRecord(
            user_id=user_id,
            conversation_id=conversation_id,
            tool_name=tool_name.strip(),
            tool_args=dict(tool_args),
            reason=reason.strip() or risk_info["description"],
            status=ApprovalStatus.PENDING,
            paused_state=enriched_state,
        )
        stored = await self.db.insert(_TABLE, user_id, record.model_dump(mode="json"))
        return _row_to_approval(stored)

    async def get_approval(self, user_id: str, approval_id: str) -> ApprovalRecord | None:
        """Fetch an approval strictly owned by `user_id`."""
        row = await self.db.get(_TABLE, user_id, approval_id)
        if row is None or str(row.get("user_id")) != str(user_id):
            return None
        return _row_to_approval(row)

    async def list_approvals(
        self,
        user_id: str,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> PaginatedResponse[ApprovalRecord]:
        """List approvals owned by `user_id`, optionally filtered by status."""
        filters = {"status": status.value} if status is not None else None
        rows = await self.db.list(
            _TABLE,
            user_id,
            filters=filters,
            limit=max(limit + offset + 50, 200),
            offset=0,
            order_by="created_at",
            descending=True,
        )
        owned = [r for r in rows if str(r.get("user_id")) == str(user_id)]
        total = len(owned)
        sliced = owned[offset : offset + limit]
        return PaginatedResponse[ApprovalRecord](
            items=[_row_to_approval(r) for r in sliced],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def process_action(
        self,
        user_id: str,
        approval_id: str,
        action: ApprovalActionRequest,
    ) -> ApprovalRecord:
        """Resolve a pending approval with `approve`, `reject`, or `edit`.

        Enforces one-shot state transitions: attempting to re-decide an already
        resolved approval raises `InvalidApprovalTransitionError`.
        """
        existing = await self.get_approval(user_id, approval_id)
        if existing is None:
            raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")

        if existing.status != ApprovalStatus.PENDING:
            raise InvalidApprovalTransitionError(
                f"Approval {approval_id!r} is already resolved with status "
                f"{existing.status.value!r} and cannot transition on action {action.action!r}."
            )

        patch: dict[str, Any] = {
            "reviewer_note": action.reviewer_note,
            "resolved_at": utc_now().isoformat(),
        }

        if action.action == "approve":
            patch["status"] = ApprovalStatus.APPROVED.value
        elif action.action == "reject":
            patch["status"] = ApprovalStatus.REJECTED.value
        elif action.action == "edit":
            if not isinstance(action.edited_args, dict):
                raise InvalidApprovalPayloadError(
                    "Action 'edit' requires 'edited_args' as a non-null JSON object."
                )
            patch["status"] = ApprovalStatus.EDITED.value
            patch["edited_args"] = dict(action.edited_args)
        else:
            raise InvalidApprovalPayloadError(f"Unsupported approval action: {action.action!r}.")

        updated = await self.db.update(_TABLE, user_id, approval_id, patch)
        if updated is None:
            raise ApprovalNotFoundError(f"Approval {approval_id!r} could not be updated.")
        return _row_to_approval(updated)

    async def load_resumable_state(self, user_id: str, approval_id: str) -> dict[str, Any]:
        """Load persisted execution state for resuming a paused agent run.

        Reads purely from the database backend so resumed runs survive process
        restarts cleanly without relying on in-memory session dicts.
        """
        record = await self.get_approval(user_id, approval_id)
        if record is None:
            raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")

        can_resume = record.status in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED}
        effective_args = (
            record.edited_args
            if record.status == ApprovalStatus.EDITED and record.edited_args is not None
            else record.tool_args
        )
        return {
            "approval_id": record.id,
            "user_id": record.user_id,
            "conversation_id": record.conversation_id,
            "status": record.status.value,
            "can_resume": can_resume,
            "tool_name": record.tool_name,
            "original_args": dict(record.tool_args),
            "effective_args": dict(effective_args),
            "reviewer_note": record.reviewer_note,
            "paused_state": dict(record.paused_state),
            "resolved_at": record.resolved_at.isoformat() if record.resolved_at else None,
        }
