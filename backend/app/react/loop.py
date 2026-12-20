"""Async Thought-Action-Observation ReAct agent loop with HITL pause/resume.

Executes bounded multi-step reasoning over the allowlisted `ToolRegistry`:
1. Uses `generate_structured()` with Pydantic v2 schema validation when the
   selected LLM tier is configured, falling back gracefully to a deterministic
   heuristic planner when no API keys are present or structured parsing fails.
2. Enforces `AgentRunRequest.max_steps` and detects repeated identical
   `(tool_name, canonical_args)` calls or A-B-A-B oscillating loops.
3. Pauses cleanly whenever a selected tool has `requires_approval=True`,
   persisting a full `paused_state` snapshot in the `approvals` table via
   `get_db()`. `resume_run()` reloads persisted state so approval resume works
   even across process restarts.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AgentStep,
    ApprovalActionRequest,
    ApprovalRecord,
    ApprovalStatus,
    LLMMessage,
    ModelTier,
    SSEEvent,
    TokenUsage,
    ToolCallRecord,
    UserProfile,
    new_id,
)
from app.llm import LLMClient, ProviderError, StructuredOutputError, generate_structured, get_llm_client
from app.react.streaming import (
    approval_required_event,
    chunk_text_tokens,
    done_event,
    error_event,
    step_event,
    token_event,
    tool_call_event,
)
from app.react.tools import (
    READABLE_TABLES,
    ToolRegistry,
    canonical_call_signature,
    get_tool_registry,
    validate_tool_arguments,
)

_MATH_EXPR_RE = re.compile(
    r"(?:calculate|compute|evaluate|solve|what\s+is)\s+(.+?)(?:\?|$)",
    re.IGNORECASE,
)
_INLINE_ARITH_RE = re.compile(
    r"(?:\b(?:sqrt|sin|cos|tan|log|log10|exp|floor|ceil|abs|round|min|max|pow)\s*\([^)]+\)"
    r"|\d+(?:\.\d+)?\s*(?:[\+\-\*\/%]|\*\*|//)\s*(?:\(?\d+(?:\.\d+)?\)?)(?:\s*(?:[\+\-\*\/%]|\*\*|//)\s*\(?\d+(?:\.\d+)?\)?)*)"
)
_EMAIL_ADDR_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SUBJECT_RE = re.compile(r"(?:subject|titled|about)\s*[:\"']?\s*([^\"'\n.;]{3,80})", re.IGNORECASE)
_BODY_RE = re.compile(r"(?:body|saying|message|text)\s*[:\"']?\s*([^\n]{3,300})", re.IGNORECASE)


class ApprovalNotFoundError(LookupError):
    """Raised when an approval record does not exist or belongs to another user."""


class ApprovalStateError(ValueError):
    """Raised when attempting to resume an approval that is no longer pending."""


class ReActDecision(BaseModel):
    """Structured decision emitted by the LLM (or heuristic fallback) each step."""

    thought: str = Field(min_length=1)
    action: Literal["tool", "final"]
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    final_answer: str | None = None


class LoopDetector:
    """Detects repeated identical tool calls and oscillating A-B-A-B cycles."""

    def __init__(self, initial_history: list[str] | None = None) -> None:
        self.history: list[str] = list(initial_history or [])

    def check_and_record(self, tool_name: str, arguments: dict[str, Any]) -> str | None:
        """Record a call signature and return a stop reason if a loop is detected."""
        sig = canonical_call_signature(tool_name, arguments)

        # Repeated identical (tool_name, canonical_args) call.
        if sig in self.history:
            return (
                f"Detected repeated identical tool call to '{tool_name}' with the same arguments. "
                "Stopping tool execution and synthesizing from gathered observations."
            )

        # Oscillating A -> B -> A -> B pattern detection.
        projected = [*self.history, sig]
        if (
            len(projected) >= 4
            and projected[-1] == projected[-3]
            and projected[-2] == projected[-4]
            and projected[-1] != projected[-2]
        ):
            return (
                "Detected an oscillating tool-call cycle (A-B-A-B). "
                "Stopping tool execution and synthesizing from gathered observations."
            )

        self.history.append(sig)
        return None

    def would_loop(self, tool_name: str, arguments: dict[str, Any]) -> str | None:
        """Check whether executing `(tool_name, arguments)` would form a loop."""
        sig = canonical_call_signature(tool_name, arguments)
        if sig in self.history:
            return (
                f"Detected repeated identical tool call to '{tool_name}' with the same arguments. "
                "Stopping tool execution and synthesizing from gathered observations."
            )
        projected = [*self.history, sig]
        if (
            len(projected) >= 4
            and projected[-1] == projected[-3]
            and projected[-2] == projected[-4]
            and projected[-1] != projected[-2]
        ):
            return (
                "Detected an oscillating tool-call cycle (A-B-A-B). "
                "Stopping tool execution and synthesizing from gathered observations."
            )
        return None


def _summarize_observation(call: ToolCallRecord) -> str:
    """Format a `ToolCallRecord` outcome concisely for steps and LLM history."""
    if call.error:
        return f"ERROR from {call.tool_name}: {call.error}"
    try:
        rendered = json.dumps(call.output, ensure_ascii=False, default=str)
    except TypeError:
        rendered = str(call.output)
    if len(rendered) > 2000:
        rendered = rendered[:2000] + "... [truncated]"
    return rendered


def _synthesize_from_steps(prompt: str, steps: list[AgentStep], reason: str | None = None) -> str:
    """Build a clear final response from collected tool observations."""
    obs_lines: list[str] = []
    for st in steps:
        if st.tool_call is None:
            continue
        call = st.tool_call
        if call.error:
            obs_lines.append(f"- `{call.tool_name}` reported an error: {call.error}")
            continue
        out = call.output
        if call.tool_name == "calculator" and isinstance(out, dict) and "result" in out:
            obs_lines.append(f"The result of `{out.get('expression')}` is **{out['result']}**.")
        elif call.tool_name == "web_search" and isinstance(out, dict):
            results = out.get("results") or []
            if results:
                snippets = [
                    f"- **{r.get('title', 'Result')}**: {r.get('snippet', '')}"
                    + (f" ({r['url']})" if r.get("url") else "")
                    for r in results[:3]
                ]
                obs_lines.append(f"Web search results for \"{out.get('query')}\":\n" + "\n".join(snippets))
            else:
                obs_lines.append(str(out.get("message") or "No web search results found."))
        elif call.tool_name == "rag_search" and isinstance(out, dict):
            hits = out.get("results") or []
            if hits:
                formatted = [
                    f"- **{h.get('filename') or h.get('document_id')}** (p.{h.get('page_number', 1)}): "
                    f"{str(h.get('excerpt', ''))[:200]}"
                    for h in hits[:3]
                ]
                obs_lines.append(f"Found {len(hits)} matching document chunk(s):\n" + "\n".join(formatted))
            else:
                obs_lines.append("No matching excerpts were found in your uploaded documents.")
        elif call.tool_name == "db_read" and isinstance(out, dict):
            rows = out.get("rows") or []
            obs_lines.append(
                f"Retrieved {out.get('count', len(rows))} record(s) from `{out.get('table')}`."
                + (f"\n```json\n{json.dumps(rows[:3], indent=2, default=str)[:900]}\n```" if rows else "")
            )
        elif call.tool_name == "send_email_draft" and isinstance(out, dict):
            obs_lines.append(
                f"Email draft sent to `{out.get('to')}` with subject \"{out.get('subject')}\" "
                f"(message id: `{out.get('message_id')}`)."
            )
        elif st.observation:
            obs_lines.append(f"- `{call.tool_name}`: {st.observation[:400]}")

    prefix = f"{reason}\n\n" if reason else ""
    if obs_lines:
        return prefix + "\n\n".join(obs_lines)
    return (
        prefix
        + f"Completed processing your request: \"{prompt}\". "
        + "Configure an LLM provider API key in `.env` (Groq, NVIDIA NIM, or Anthropic) "
        + "for full open-ended reasoning, or use explicit tool prompts (calculator, web search, "
        + "RAG document search, DB read, or send email draft)."
    )


def _extract_math_expression(prompt: str) -> str | None:
    match = _MATH_EXPR_RE.search(prompt)
    if match:
        candidate = match.group(1).strip().rstrip(".,;")
        if any(ch.isdigit() for ch in candidate) and any(
            op in candidate for op in ("+", "-", "*", "/", "%", "(", ")")
        ):
            return candidate
        if re.search(r"\b(?:sqrt|sin|cos|tan|log|log10|exp|floor|ceil|abs|round|min|max|pow)\s*\(", candidate):
            return candidate

    inline = _INLINE_ARITH_RE.search(prompt)
    if inline:
        return inline.group(0).strip()
    return None


def heuristic_decide(
    prompt: str,
    steps: list[AgentStep],
    allowed_names: list[str],
) -> ReActDecision:
    """Deterministic fallback planner used when no LLM key is configured or parsing fails."""
    # After at least one tool observation, synthesize immediately.
    if any(s.tool_call is not None for s in steps):
        return ReActDecision(
            thought="Synthesizing final answer from the tool observation(s).",
            action="final",
            final_answer=_synthesize_from_steps(prompt, steps),
        )

    lower = prompt.lower()

    # 1. Email draft (HITL approval demo).
    if "send_email_draft" in allowed_names and (
        "send email" in lower or "send an email" in lower or "email draft" in lower
    ):
        email_match = _EMAIL_ADDR_RE.search(prompt)
        recipient = email_match.group(0) if email_match else "recipient@example.com"
        subj_match = _SUBJECT_RE.search(prompt)
        subject = subj_match.group(1).strip() if subj_match else "AgentForge Update"
        body_match = _BODY_RE.search(prompt)
        body = body_match.group(1).strip() if body_match else prompt
        return ReActDecision(
            thought="User requested sending an email draft. This tool requires human approval.",
            action="tool",
            tool_name="send_email_draft",
            tool_args={"to": recipient, "subject": subject, "body": body},
        )

    # 2. Calculator for arithmetic/math prompts.
    if "calculator" in allowed_names:
        expr = _extract_math_expression(prompt)
        if expr:
            return ReActDecision(
                thought=f"Using the safe AST calculator to evaluate `{expr}`.",
                action="tool",
                tool_name="calculator",
                tool_args={"expression": expr},
            )

    # 3. Read-only DB inspection.
    if "db_read" in allowed_names and any(
        kw in lower for kw in ("list ", "show my ", "read table", "from database", "db_read", "check my ")
    ):
        matched_table: str | None = None
        for tbl in sorted(READABLE_TABLES):
            if tbl in lower or tbl.replace("_", " ") in lower:
                matched_table = tbl
                break
        if matched_table is not None:
            return ReActDecision(
                thought=f"Querying the allowlisted read-only table `{matched_table}` scoped to the user.",
                action="tool",
                tool_name="db_read",
                tool_args={"table": matched_table, "limit": 10},
            )

    # 4. RAG document search.
    if "rag_search" in allowed_names and any(
        kw in lower for kw in ("document", "documents", "pdf", "uploaded", "knowledge base", "rag", "policy", "notes")
    ):
        return ReActDecision(
            thought="Searching uploaded document chunks for relevant context.",
            action="tool",
            tool_name="rag_search",
            tool_args={"query": prompt, "top_k": 5},
        )

    # 5. Web search.
    if "web_search" in allowed_names and any(
        kw in lower for kw in ("search the web", "search for", "web search", "look up", "latest ", "who is ", "what happened")
    ):
        cleaned_query = re.sub(
            r"^(?:search\s+(?:the\s+web\s+)?for|web\s+search|look\s+up)\s+",
            "",
            prompt.strip(),
            flags=re.IGNORECASE,
        ).strip()
        return ReActDecision(
            thought=f"Searching the public web via DuckDuckGo Instant Answer API for \"{cleaned_query}\".",
            action="tool",
            tool_name="web_search",
            tool_args={"query": cleaned_query or prompt, "max_results": 5},
        )

    return ReActDecision(
        thought="Answering directly without needing an external tool.",
        action="final",
        final_answer=_synthesize_from_steps(prompt, steps),
    )


def _build_system_prompt(registry: ToolRegistry, enabled_tools: list[str] | None) -> str:
    schemas = registry.get_all_json_schemas(enabled_tools)
    tool_block = json.dumps(schemas, indent=2)
    return (
        "You are AgentForge, a careful ReAct agent operating in Thought -> Action -> Observation steps.\n"
        "You may ONLY invoke tools from the explicit JSON Schema allowlist below.\n"
        "Never invent tool names or arguments. Never repeat an identical tool call that already ran.\n"
        "Once you have enough information from observations, set `action=\"final\"` and provide `final_answer`.\n"
        "Tools marked `requires_approval: true` will automatically pause for human review.\n\n"
        f"Allowed tools:\n{tool_block}"
    )


def _build_messages(
    prompt: str,
    steps: list[AgentStep],
    registry: ToolRegistry,
    enabled_tools: list[str] | None,
) -> list[LLMMessage]:
    messages: list[LLMMessage] = [
        LLMMessage(role="system", content=_build_system_prompt(registry, enabled_tools)),
        LLMMessage(role="user", content=prompt),
    ]
    for st in steps:
        if st.tool_call is not None:
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=(
                        f"Thought: {st.thought}\n"
                        f"Action: {st.tool_call.tool_name}({json.dumps(st.tool_call.arguments, default=str)})"
                    ),
                )
            )
            messages.append(
                LLMMessage(
                    role="tool",
                    name=st.tool_call.tool_name,
                    tool_call_id=st.tool_call.id,
                    content=st.observation or "",
                )
            )
        elif st.observation:
            messages.append(LLMMessage(role="assistant", content=f"Thought: {st.thought}"))
            messages.append(LLMMessage(role="user", content=f"Observation: {st.observation}"))
    return messages


def _add_usage(total: TokenUsage, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=total.prompt_tokens + prompt_tokens,
        completion_tokens=total.completion_tokens + completion_tokens,
        total_tokens=total.total_tokens + total_tokens,
    )


async def _decide_next_step(
    *,
    prompt: str,
    steps: list[AgentStep],
    tier: ModelTier,
    enabled_tools: list[str] | None,
    llm_client: LLMClient,
    registry: ToolRegistry,
) -> tuple[ReActDecision, TokenUsage, float]:
    """Ask the LLM for a structured `ReActDecision`, falling back to heuristics."""
    allowed_names = registry.resolve_allowed_names(enabled_tools)
    try:
        provider = llm_client.get_provider(tier)
        is_ready = provider.is_configured
    except ProviderError:
        is_ready = False

    if not is_ready:
        return heuristic_decide(prompt, steps, allowed_names), TokenUsage(), 0.0

    messages = _build_messages(prompt, steps, registry, enabled_tools)
    try:
        decision, llm_resp = await generate_structured(
            llm_client,
            response_model=ReActDecision,
            messages=messages,
            tier=tier,
            temperature=0.1,
            max_tokens=1024,
            max_retries=2,
        )
        return decision, llm_resp.usage, llm_resp.cost_usd
    except (StructuredOutputError, ProviderError):
        return heuristic_decide(prompt, steps, allowed_names), TokenUsage(), 0.0


async def _create_hitl_approval(
    *,
    db: DatabaseBackend,
    user: UserProfile,
    run_id: str,
    trace_id: str,
    request: AgentRunRequest,
    tier: ModelTier,
    step_index: int,
    thought: str,
    tool_call_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
    steps: list[AgentStep],
    call_history: list[str],
    usage: TokenUsage,
    cost_usd: float,
) -> ApprovalRecord:
    """Persist a pending HITL approval record with full resumable run state."""
    paused_state: dict[str, Any] = {
        "run_id": run_id,
        "trace_id": trace_id,
        "prompt": request.prompt,
        "conversation_id": request.conversation_id,
        "tier": tier.value,
        "max_steps": request.max_steps,
        "enabled_tools": request.enabled_tools,
        "metadata": request.metadata,
        "pending_step_index": step_index,
        "pending_thought": thought,
        "pending_tool_call_id": tool_call_id,
        "pending_tool_name": tool_name,
        "pending_tool_args": tool_args,
        "steps": [s.model_dump(mode="json") for s in steps],
        "call_history": list(call_history),
        "usage": usage.model_dump(mode="json"),
        "cost_usd": cost_usd,
    }

    approval = ApprovalRecord(
        user_id=user.id,
        conversation_id=request.conversation_id,
        tool_name=tool_name,
        tool_args=tool_args,
        reason=(
            f"Tool '{tool_name}' requires human approval before execution. "
            f"Agent reasoning: {thought}"
        ),
        status=ApprovalStatus.PENDING,
        paused_state=paused_state,
    )
    stored = await db.insert("approvals", user.id, approval.model_dump(mode="json"))
    return ApprovalRecord.model_validate(stored)


async def _execute_react_stream(
    *,
    run_id: str,
    trace_id: str,
    prompt: str,
    conversation_id: str | None,
    tier: ModelTier,
    max_steps: int,
    enabled_tools: list[str] | None,
    metadata: dict[str, Any],
    user: UserProfile,
    db: DatabaseBackend,
    llm_client: LLMClient,
    registry: ToolRegistry,
    initial_steps: list[AgentStep] | None = None,
    initial_history: list[str] | None = None,
    initial_usage: TokenUsage | None = None,
    initial_cost_usd: float = 0.0,
    start_step_index: int = 0,
) -> AsyncIterator[SSEEvent]:
    """Core async ReAct generator yielding structured `SSEEvent` frames."""
    started = time.perf_counter()
    steps: list[AgentStep] = list(initial_steps or [])
    detector = LoopDetector(initial_history=initial_history)
    total_usage = initial_usage or TokenUsage()
    total_cost = initial_cost_usd

    request_snapshot = AgentRunRequest(
        prompt=prompt,
        conversation_id=conversation_id,
        tier=tier,
        max_steps=max_steps,
        enabled_tools=enabled_tools,
        metadata=metadata,
    )

    event_seq = 0

    def next_id() -> str:
        nonlocal event_seq
        event_seq += 1
        return str(event_seq)

    final_answer = ""
    status: Literal["completed", "paused_for_approval", "failed"] = "completed"
    pending_approval_id: str | None = None

    for step_index in range(start_step_index, max_steps):
        decision, step_usage, step_cost = await _decide_next_step(
            prompt=prompt,
            steps=steps,
            tier=tier,
            enabled_tools=enabled_tools,
            llm_client=llm_client,
            registry=registry,
        )
        total_usage = _add_usage(
            total_usage,
            step_usage.prompt_tokens,
            step_usage.completion_tokens,
            step_usage.total_tokens,
        )
        total_cost = round(total_cost + step_cost, 8)

        # Final answer branch.
        if decision.action == "final" or not decision.tool_name:
            final_answer = (decision.final_answer or "").strip() or _synthesize_from_steps(prompt, steps)
            final_step = AgentStep(
                step_index=step_index,
                thought=decision.thought,
                is_final=True,
            )
            steps.append(final_step)
            yield step_event(final_step, event_id=next_id())
            break

        tool_name = decision.tool_name.strip()
        raw_args = decision.tool_args if isinstance(decision.tool_args, dict) else {}

        # Loop detection before running the tool.
        loop_reason = detector.would_loop(tool_name, raw_args)
        if loop_reason is not None:
            final_answer = _synthesize_from_steps(prompt, steps, reason=loop_reason)
            stop_step = AgentStep(
                step_index=step_index,
                thought=loop_reason,
                is_final=True,
            )
            steps.append(stop_step)
            yield step_event(stop_step, event_id=next_id())
            break

        # Check allowlist & approval metadata.
        tool_entry = registry.get_tool(tool_name, enabled_tools=enabled_tools)
        if tool_entry is not None and tool_entry.definition.requires_approval:
            # Validate arguments before pausing so reviewers see valid args.
            try:
                validated_args = validate_tool_arguments(tool_entry.definition, raw_args)
            except ValueError as exc:
                bad_call = ToolCallRecord(
                    tool_name=tool_name,
                    arguments=raw_args,
                    error=f"Invalid arguments: {exc}",
                    requires_approval=True,
                )
                observation = _summarize_observation(bad_call)
                err_step = AgentStep(
                    step_index=step_index,
                    thought=decision.thought,
                    tool_call=bad_call,
                    observation=observation,
                    is_final=False,
                )
                steps.append(err_step)
                yield step_event(err_step, event_id=next_id())
                yield tool_call_event(bad_call, step_index=step_index, event_id=next_id())
                detector.check_and_record(tool_name, raw_args)
                continue

            tool_call_id = str(uuid4())
            approval = await _create_hitl_approval(
                db=db,
                user=user,
                run_id=run_id,
                trace_id=trace_id,
                request=request_snapshot,
                tier=tier,
                step_index=step_index,
                thought=decision.thought,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_args=validated_args,
                steps=steps,
                call_history=detector.history,
                usage=total_usage,
                cost_usd=total_cost,
            )
            pending_call = ToolCallRecord(
                id=tool_call_id,
                tool_name=tool_name,
                arguments=validated_args,
                requires_approval=True,
                approval_id=approval.id,
            )
            pause_step = AgentStep(
                step_index=step_index,
                thought=decision.thought,
                tool_call=pending_call,
                observation=f"Paused awaiting human approval (approval_id={approval.id}).",
                is_final=False,
            )
            steps.append(pause_step)
            status = "paused_for_approval"
            pending_approval_id = approval.id

            yield step_event(pause_step, event_id=next_id())
            yield tool_call_event(pending_call, step_index=step_index, event_id=next_id())
            yield approval_required_event(approval, run_id=run_id, event_id=next_id())
            break

        # Record signature and execute allowlisted tool.
        detector.check_and_record(tool_name, raw_args)
        call_record = await registry.execute(
            tool_name,
            raw_args,
            user_id=user.id,
            db=db,
            enabled_tools=enabled_tools,
        )
        observation = _summarize_observation(call_record)
        action_step = AgentStep(
            step_index=step_index,
            thought=decision.thought,
            tool_call=call_record,
            observation=observation,
            is_final=False,
        )
        steps.append(action_step)
        yield step_event(action_step, event_id=next_id())
        yield tool_call_event(call_record, step_index=step_index, event_id=next_id())
    else:
        # Step budget exhausted — force graceful synthesis.
        limit_msg = (
            f"Reached maximum step limit ({max_steps}). "
            "Synthesizing best answer from collected observations."
        )
        final_answer = _synthesize_from_steps(prompt, steps, reason=limit_msg)
        budget_step = AgentStep(
            step_index=max_steps,
            thought=limit_msg,
            is_final=True,
        )
        steps.append(budget_step)
        yield step_event(budget_step, event_id=next_id())

    if status == "completed" and final_answer:
        for chunk in chunk_text_tokens(final_answer):
            yield token_event(chunk, event_id=next_id())

    response = AgentRunResponse(
        run_id=run_id,
        conversation_id=conversation_id,
        status=status,
        final_answer=final_answer,
        steps=steps,
        pending_approval_id=pending_approval_id,
        trace_id=trace_id,
        model_tier=tier,
        usage=total_usage,
        cost_usd=total_cost,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    yield done_event(response, event_id=next_id())


async def run_agent(
    request: AgentRunRequest,
    user: UserProfile,
    *,
    db: DatabaseBackend | None = None,
    llm_client: LLMClient | None = None,
    registry: ToolRegistry | None = None,
) -> AgentRunResponse:
    """Execute a full ReAct run and return the final `AgentRunResponse`."""
    active_db = db or get_db()
    active_llm = llm_client or get_llm_client()
    active_registry = registry or get_tool_registry()
    tier = request.tier or ModelTier.SMALL

    final_response: AgentRunResponse | None = None
    async for evt in _execute_react_stream(
        run_id=new_id(),
        trace_id=new_id(),
        prompt=request.prompt,
        conversation_id=request.conversation_id,
        tier=tier,
        max_steps=request.max_steps,
        enabled_tools=request.enabled_tools,
        metadata=request.metadata,
        user=user,
        db=active_db,
        llm_client=active_llm,
        registry=active_registry,
    ):
        if evt.event == "done":
            final_response = AgentRunResponse.model_validate(evt.data)

    if final_response is None:
        raise RuntimeError("ReAct stream completed without emitting a terminal done event.")
    return final_response


async def stream_agent_events(
    request: AgentRunRequest,
    user: UserProfile,
    *,
    db: DatabaseBackend | None = None,
    llm_client: LLMClient | None = None,
    registry: ToolRegistry | None = None,
) -> AsyncIterator[SSEEvent]:
    """Stream SSE events for a live ReAct run, catching unexpected errors safely."""
    active_db = db or get_db()
    active_llm = llm_client or get_llm_client()
    active_registry = registry or get_tool_registry()
    tier = request.tier or ModelTier.SMALL

    try:
        async for evt in _execute_react_stream(
            run_id=new_id(),
            trace_id=new_id(),
            prompt=request.prompt,
            conversation_id=request.conversation_id,
            tier=tier,
            max_steps=request.max_steps,
            enabled_tools=request.enabled_tools,
            metadata=request.metadata,
            user=user,
            db=active_db,
            llm_client=active_llm,
            registry=active_registry,
        ):
            yield evt
    except Exception as exc:
        yield error_event(
            "agent_execution_error",
            f"Agent execution failed: {exc}",
            details={"error_type": type(exc).__name__},
        )


async def resume_run(
    approval_id: str,
    action_req: ApprovalActionRequest,
    user: UserProfile,
    *,
    db: DatabaseBackend | None = None,
    llm_client: LLMClient | None = None,
    registry: ToolRegistry | None = None,
) -> AgentRunResponse:
    """Reload a paused ReAct run from `approvals`, apply the human decision, and resume."""
    active_db = db or get_db()
    active_llm = llm_client or get_llm_client()
    active_registry = registry or get_tool_registry()

    row = await active_db.get("approvals", user.id, approval_id)
    if row is None:
        raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")

    approval = ApprovalRecord.model_validate(row)
    if approval.status != ApprovalStatus.PENDING:
        raise ApprovalStateError(
            f"Approval {approval_id!r} has already been resolved with status '{approval.status.value}'."
        )

    paused = approval.paused_state or {}
    run_id = str(paused.get("run_id") or new_id())
    trace_id = str(paused.get("trace_id") or new_id())
    prompt = str(paused.get("prompt") or "")
    conversation_id = paused.get("conversation_id") or approval.conversation_id
    tier_raw = str(paused.get("tier") or ModelTier.SMALL.value)
    tier = ModelTier(tier_raw) if tier_raw in {t.value for t in ModelTier} else ModelTier.SMALL
    max_steps = max(1, min(int(paused.get("max_steps") or 6), 20))
    enabled_tools = paused.get("enabled_tools")
    metadata = paused.get("metadata") if isinstance(paused.get("metadata"), dict) else {}

    pending_step_index = int(paused.get("pending_step_index") or 0)
    pending_thought = str(paused.get("pending_thought") or "Executing approved tool action.")
    pending_tool_call_id = str(paused.get("pending_tool_call_id") or new_id())
    pending_tool_name = str(paused.get("pending_tool_name") or approval.tool_name)
    pending_tool_args = (
        dict(paused["pending_tool_args"])
        if isinstance(paused.get("pending_tool_args"), dict)
        else dict(approval.tool_args)
    )
    prior_steps = [
        AgentStep.model_validate(item) for item in (paused.get("steps") or [])
    ]
    call_history = [str(sig) for sig in (paused.get("call_history") or [])]
    prior_usage = TokenUsage.model_validate(paused.get("usage") or {})
    prior_cost = float(paused.get("cost_usd") or 0.0)

    resolved_at = datetime.now(timezone.utc).isoformat()

    if action_req.action == "edit":
        if action_req.edited_args is None:
            raise ValueError("edited_args must be provided when action='edit'.")
        effective_args = dict(action_req.edited_args)
        new_status = ApprovalStatus.EDITED
    elif action_req.action == "approve":
        effective_args = dict(pending_tool_args)
        new_status = ApprovalStatus.APPROVED
    else:
        effective_args = dict(pending_tool_args)
        new_status = ApprovalStatus.REJECTED

    await active_db.update(
        "approvals",
        user.id,
        approval.id,
        {
            "status": new_status.value,
            "edited_args": action_req.edited_args if action_req.action == "edit" else None,
            "reviewer_note": action_req.reviewer_note,
            "resolved_at": resolved_at,
        },
    )

    if new_status == ApprovalStatus.REJECTED:
        note_suffix = f" Reviewer note: {action_req.reviewer_note}" if action_req.reviewer_note else ""
        rejected_call = ToolCallRecord(
            id=pending_tool_call_id,
            tool_name=pending_tool_name,
            arguments=effective_args,
            error=f"Action rejected by human reviewer.{note_suffix}",
            requires_approval=True,
            approval_id=approval.id,
        )
        prior_steps.append(
            AgentStep(
                step_index=pending_step_index,
                thought=pending_thought,
                tool_call=rejected_call,
                observation=f"Human reviewer rejected '{pending_tool_name}'.{note_suffix}",
                is_final=False,
            )
        )
        final_answer = (
            f"The pending `{pending_tool_name}` action was rejected and was not executed."
            + (f" Note: {action_req.reviewer_note}" if action_req.reviewer_note else "")
        )
        prior_steps.append(
            AgentStep(
                step_index=pending_step_index + 1,
                thought="Respecting human rejection and concluding the run without executing the risky tool.",
                is_final=True,
            )
        )
        return AgentRunResponse(
            run_id=run_id,
            conversation_id=conversation_id,
            status="completed",
            final_answer=final_answer,
            steps=prior_steps,
            trace_id=trace_id,
            model_tier=tier,
            usage=prior_usage,
            cost_usd=prior_cost,
            latency_ms=0.0,
        )

    # Approved or edited: execute the previously paused tool once human sign-off is stored.
    executed_call = await active_registry.execute(
        pending_tool_name,
        effective_args,
        user_id=user.id,
        db=active_db,
        enabled_tools=enabled_tools,
        call_id=pending_tool_call_id,
    )
    executed_call = executed_call.model_copy(
        update={"requires_approval": True, "approval_id": approval.id}
    )
    observation = _summarize_observation(executed_call)
    call_history.append(canonical_call_signature(pending_tool_name, effective_args))
    prior_steps.append(
        AgentStep(
            step_index=pending_step_index,
            thought=pending_thought,
            tool_call=executed_call,
            observation=observation,
            is_final=False,
        )
    )

    next_step_idx = pending_step_index + 1
    effective_max_steps = max(max_steps, next_step_idx + 1)

    final_response: AgentRunResponse | None = None
    async for evt in _execute_react_stream(
        run_id=run_id,
        trace_id=trace_id,
        prompt=prompt,
        conversation_id=conversation_id,
        tier=tier,
        max_steps=effective_max_steps,
        enabled_tools=enabled_tools,
        metadata=metadata,
        user=user,
        db=active_db,
        llm_client=active_llm,
        registry=active_registry,
        initial_steps=prior_steps,
        initial_history=call_history,
        initial_usage=prior_usage,
        initial_cost_usd=prior_cost,
        start_step_index=next_step_idx,
    ):
        if evt.event == "done":
            final_response = AgentRunResponse.model_validate(evt.data)

    if final_response is None:
        raise RuntimeError("Resumed ReAct run failed to emit a terminal done event.")
    return final_response
