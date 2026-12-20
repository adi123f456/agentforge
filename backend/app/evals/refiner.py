"""Generate -> Critique -> Revise self-improvement loop for evaluations.

Produces an initial candidate draft, critiques missing facts or grounding gaps
via `generate_structured` (with a deterministic offline critique fallback),
revises the draft to address those points, and scores both versions so callers
can inspect the exact quality `score_delta`.
"""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import BaseModel, Field

from app.core.schemas import EvalScores, LLMMessage, ModelTier, TokenUsage
from app.evals.judge import _tokenize_content, evaluate_response
from app.llm.base import LLMClient, ProviderError, get_llm_client
from app.llm.structured import StructuredOutputError, generate_structured

AnswerGenerator = Callable[[str, str | None], Awaitable[str]]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class CritiquePayload(BaseModel):
    """Structured critique points identifying gaps in a candidate answer."""

    critique_points: list[str] = Field(
        default_factory=list,
        description="Actionable issues covering accuracy, grounding, or completeness.",
    )
    missing_terms: list[str] = Field(
        default_factory=list,
        description="Specific facts, entities, or constraints absent from the draft.",
    )


class RefinementResult(BaseModel):
    """Complete audit record for a Generate -> Critique -> Revise cycle."""

    initial_draft: str
    critique_points: list[str] = Field(default_factory=list)
    revised_answer: str
    initial_scores: EvalScores
    revised_scores: EvalScores
    revised_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    revised_rationale: str = ""
    score_delta: float = 0.0
    scoring_mode: Literal["llm", "lexical_fallback", "mixed"] = "lexical_fallback"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


def _is_tier_configured(client: LLMClient, tier: ModelTier) -> bool:
    try:
        provider = client.get_provider(tier)
    except ProviderError:
        return False
    return bool(provider.is_configured)


def _add_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def _offline_draft(question: str, context: str | None, *, partial: bool) -> str:
    """Synthesize a deterministic grounded draft when no live LLM key exists."""
    if not context or not context.strip():
        return f"Regarding '{question.strip()}': insufficient reference context was provided to verify details."

    sentences = _split_sentences(context)
    if not sentences:
        return context.strip()

    q_tokens = set(_tokenize_content(question))
    ranked = sorted(
        sentences,
        key=lambda sent: len(q_tokens & set(_tokenize_content(sent))),
        reverse=True,
    )
    if partial:
        return ranked[0]
    selected = ranked[: max(2, len(sentences))]
    return " ".join(selected)


def _offline_critique(
    *,
    question: str,
    draft: str,
    context: str | None,
    expected_output: str | None,
) -> CritiquePayload:
    draft_tokens = set(_tokenize_content(draft))
    target_source = " ".join(part for part in (context or "", expected_output or "") if part.strip())
    target_tokens = _tokenize_content(target_source) if target_source else _tokenize_content(question)

    missing: list[str] = []
    seen: set[str] = set()
    for tok in target_tokens:
        if tok not in draft_tokens and tok not in seen:
            seen.add(tok)
            missing.append(tok)

    points: list[str] = []
    if context and context.strip():
        missing_in_ctx = [tok for tok in _tokenize_content(context) if tok not in draft_tokens]
        if missing_in_ctx:
            points.append(
                f"Incorporate omitted reference details covering: {', '.join(list(dict.fromkeys(missing_in_ctx))[:6])}."
            )
    if missing:
        points.append(
            f"Address missing key concepts for completeness: {', '.join(missing[:6])}."
        )
    if len(draft.split()) < 14:
        points.append("Expand the draft into a complete, direct answer rather than a single fragment.")
    if not points:
        points.append("Tighten phrasing for precision and verify every claim aligns with the context.")

    return CritiquePayload(critique_points=points, missing_terms=missing[:10])


def _offline_revise(
    *,
    question: str,
    draft: str,
    context: str | None,
    critique: CritiquePayload,
) -> str:
    if not context or not context.strip():
        if critique.missing_terms:
            return f"{draft} Note: verify details regarding {', '.join(critique.missing_terms[:5])}."
        return draft

    sentences = _split_sentences(context)
    missing_set = set(critique.missing_terms)
    draft_lower = draft.lower()
    additions: list[str] = []
    for sent in sentences:
        if sent.lower() in draft_lower:
            continue
        sent_tokens = set(_tokenize_content(sent))
        if not missing_set or (sent_tokens & missing_set):
            additions.append(sent)

    if not additions:
        additions = [s for s in sentences if s.lower() not in draft_lower]

    combined = " ".join([draft.strip(), *additions]).strip()
    if not combined:
        return f"Unable to synthesize an answer for '{question.strip()}'."
    return combined


async def generate_initial_draft(
    *,
    question: str,
    context: str | None = None,
    tier: ModelTier = ModelTier.SMALL,
    llm_client: LLMClient | None = None,
    partial_offline: bool = False,
) -> tuple[str, TokenUsage, float, float, Literal["llm", "lexical_fallback"]]:
    """Generate a first-pass answer using the LLM or a deterministic offline draft."""
    client = llm_client or get_llm_client()
    if not _is_tier_configured(client, tier):
        start = time.perf_counter()
        text = _offline_draft(question, context, partial=partial_offline)
        return text, TokenUsage(), 0.0, round((time.perf_counter() - start) * 1000.0, 2), "lexical_fallback"

    system = (
        "Answer the question concisely and accurately using ONLY the provided reference "
        "context when available. If the context does not contain the answer, state that clearly."
    )
    user = f"Question:\n{question}\n\nReference Context:\n{context or '(none provided)'}"
    try:
        resp = await client.chat(user, tier=tier, system=system, temperature=0.2, max_tokens=512)
        return resp.content.strip(), resp.usage, resp.cost_usd, resp.latency_ms, "llm"
    except ProviderError:
        text = _offline_draft(question, context, partial=partial_offline)
        return text, TokenUsage(), 0.0, 0.0, "lexical_fallback"


async def critique_draft(
    *,
    question: str,
    draft: str,
    context: str | None = None,
    expected_output: str | None = None,
    tier: ModelTier = ModelTier.MID,
    llm_client: LLMClient | None = None,
) -> tuple[CritiquePayload, TokenUsage, float, float]:
    """Critique a candidate draft for factual gaps, missing details, or weak grounding."""
    client = llm_client or get_llm_client()
    if not _is_tier_configured(client, tier):
        payload = _offline_critique(
            question=question,
            draft=draft,
            context=context,
            expected_output=expected_output,
        )
        return payload, TokenUsage(), 0.0, 0.0

    system = (
        "You are a rigorous answer critic. Inspect the candidate draft against the question "
        "and reference context. List concrete critique points and any omitted facts or terms."
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Reference Context:\n{context or '(none provided)'}\n\n"
        f"Draft Answer:\n{draft}\n\n"
        "Return structured JSON listing critique_points and missing_terms."
    )
    try:
        parsed, resp = await generate_structured(
            client,
            response_model=CritiquePayload,
            messages=[
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=user),
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=400,
            max_retries=2,
        )
        return parsed, resp.usage, resp.cost_usd, resp.latency_ms
    except (ProviderError, StructuredOutputError):
        payload = _offline_critique(
            question=question,
            draft=draft,
            context=context,
            expected_output=expected_output,
        )
        return payload, TokenUsage(), 0.0, 0.0


async def revise_draft(
    *,
    question: str,
    draft: str,
    critique: CritiquePayload,
    context: str | None = None,
    tier: ModelTier = ModelTier.SMALL,
    llm_client: LLMClient | None = None,
) -> tuple[str, TokenUsage, float, float]:
    """Revise a draft answer to resolve every critique point."""
    client = llm_client or get_llm_client()
    if not _is_tier_configured(client, tier):
        revised = _offline_revise(
            question=question,
            draft=draft,
            context=context,
            critique=critique,
        )
        return revised, TokenUsage(), 0.0, 0.0

    bullet_list = "\n".join(f"- {point}" for point in critique.critique_points)
    system = (
        "You are revising a draft answer using critic feedback. Produce a clear, grounded, "
        "complete final answer strictly faithful to the reference context."
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Reference Context:\n{context or '(none provided)'}\n\n"
        f"Initial Draft:\n{draft}\n\n"
        f"Critique Feedback:\n{bullet_list}\n\n"
        "Provide only the improved final answer."
    )
    try:
        resp = await client.chat(user, tier=tier, system=system, temperature=0.1, max_tokens=600)
        return resp.content.strip() or draft, resp.usage, resp.cost_usd, resp.latency_ms
    except ProviderError:
        revised = _offline_revise(
            question=question,
            draft=draft,
            context=context,
            critique=critique,
        )
        return revised, TokenUsage(), 0.0, 0.0


async def run_refine_loop(
    *,
    question: str,
    expected_output: str,
    context: str | None = None,
    generator_tier: ModelTier = ModelTier.SMALL,
    judge_tier: ModelTier = ModelTier.MID,
    llm_client: LLMClient | None = None,
    answer_generator: AnswerGenerator | None = None,
) -> RefinementResult:
    """Execute Generate -> Critique -> Revise and score both initial and revised drafts."""
    start = time.perf_counter()
    usage = TokenUsage()
    cost_usd = 0.0
    modes: set[str] = set()

    if answer_generator is not None:
        initial_draft = (await answer_generator(question, context)).strip()
    else:
        initial_draft, d_usage, d_cost, _, d_mode = await generate_initial_draft(
            question=question,
            context=context,
            tier=generator_tier,
            llm_client=llm_client,
            partial_offline=True,
        )
        usage = _add_usage(usage, d_usage)
        cost_usd += d_cost
        modes.add(d_mode)

    initial_eval = await evaluate_response(
        question=question,
        expected_output=expected_output,
        actual_output=initial_draft,
        context=context,
        tier=judge_tier,
        llm_client=llm_client,
    )
    usage = _add_usage(usage, initial_eval.usage)
    cost_usd += initial_eval.cost_usd
    modes.add(initial_eval.scoring_mode)

    critique, c_usage, c_cost, _ = await critique_draft(
        question=question,
        draft=initial_draft,
        context=context,
        expected_output=expected_output,
        tier=judge_tier,
        llm_client=llm_client,
    )
    usage = _add_usage(usage, c_usage)
    cost_usd += c_cost

    revised_answer, r_usage, r_cost, _ = await revise_draft(
        question=question,
        draft=initial_draft,
        critique=critique,
        context=context,
        tier=generator_tier,
        llm_client=llm_client,
    )
    usage = _add_usage(usage, r_usage)
    cost_usd += r_cost

    revised_eval = await evaluate_response(
        question=question,
        expected_output=expected_output,
        actual_output=revised_answer,
        context=context,
        tier=judge_tier,
        llm_client=llm_client,
    )
    usage = _add_usage(usage, revised_eval.usage)
    cost_usd += revised_eval.cost_usd
    modes.add(revised_eval.scoring_mode)

    if modes == {"llm"}:
        scoring_mode: Literal["llm", "lexical_fallback", "mixed"] = "llm"
    elif modes == {"lexical_fallback"}:
        scoring_mode = "lexical_fallback"
    else:
        scoring_mode = "mixed"

    score_delta = round(revised_eval.scores.overall - initial_eval.scores.overall, 4)
    total_latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return RefinementResult(
        initial_draft=initial_draft,
        critique_points=critique.critique_points,
        revised_answer=revised_answer,
        initial_scores=initial_eval.scores,
        revised_scores=revised_eval.scores,
        revised_completeness=revised_eval.completeness,
        revised_rationale=revised_eval.rationale,
        score_delta=score_delta,
        scoring_mode=scoring_mode,
        usage=usage,
        cost_usd=round(cost_usd, 8),
        latency_ms=total_latency_ms,
    )
