"""AgentForge Automation & Leads domain package.

Exports the combined FastAPI ``router`` mounting both ``/api/automations`` and
``/api/leads`` endpoints, along with the declarative workflow engine, lead
qualification pipeline, cron schedule validator, and constant-time webhook
HMAC-SHA256 verification helpers.
"""

from app.automations.leads import (
    LEAD_WORKFLOW_TEMPLATE_ID,
    CompanyResearchSummary,
    LeadNotFoundError,
    LeadQualificationOutput,
    build_lead_workflow_request,
    create_lead,
    draft_outreach_approval,
    get_lead,
    list_leads,
    qualify_lead,
    research_company,
    score_lead,
)
from app.automations.router import automations_router, leads_router, router
from app.automations.scheduler import (
    CronSchedule,
    CronValidationError,
    describe_cron,
    next_run_time,
    parse_cron,
    preview_next_runs,
    validate_cron,
)
from app.automations.security import (
    SIGNATURE_HEADER,
    compute_webhook_signature,
    generate_webhook_secret,
    resolve_webhook_secret,
    verify_webhook_signature,
)
from app.automations.workflow import (
    SUPPORTED_TRIGGER_KINDS,
    ExecutionResult,
    WorkflowValidationError,
    build_execution_order,
    compute_backoff_seconds,
    execute_automation,
    normalize_trigger_type,
    validate_trigger_config,
)

__all__ = [
    "LEAD_WORKFLOW_TEMPLATE_ID",
    "SIGNATURE_HEADER",
    "SUPPORTED_TRIGGER_KINDS",
    "CompanyResearchSummary",
    "CronSchedule",
    "CronValidationError",
    "ExecutionResult",
    "LeadNotFoundError",
    "LeadQualificationOutput",
    "WorkflowValidationError",
    "automations_router",
    "build_execution_order",
    "build_lead_workflow_request",
    "compute_backoff_seconds",
    "compute_webhook_signature",
    "create_lead",
    "describe_cron",
    "draft_outreach_approval",
    "execute_automation",
    "generate_webhook_secret",
    "get_lead",
    "leads_router",
    "list_leads",
    "next_run_time",
    "normalize_trigger_type",
    "parse_cron",
    "preview_next_runs",
    "qualify_lead",
    "research_company",
    "resolve_webhook_secret",
    "router",
    "score_lead",
    "validate_cron",
    "validate_trigger_config",
    "verify_webhook_signature",
]
