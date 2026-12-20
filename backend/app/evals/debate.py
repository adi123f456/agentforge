"""Multi-agent Debate engine with proponent, opponent, and impartial judge.

Runs 1 to 5 structured debate rounds pitting a `proponent` advocate against an
`opponent` critic, then invokes a judge agent to produce a validated
`DebateVerdict` (`winner`: `proponent` | `opponent` | `draw`, `confidence`,
`summary`, `key_strengths`, `unresolved_risks`). Uses `generate_structured`
with a deterministic offline fallback so demos and tests work without API keys.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from app.core.schemas import (
    DebateRequest,
    DebateResponse,
    DebateRound,
    DebateVerdict,
    LLMMessage,
    ModelTier,
    TokenUsage,
)
from app.llm.base import LLMClient, ProviderError, get_llm_client
from app.llm.structured import StructuredOutputError, generate_structured


class DebateArgument(BaseModel):
    """Structured single-turn argument produced by a debating agent."""

    argument: str = Field(description="Clear, persuasive 2-4 sentence debate argument.")
    key_claim: str = Field(description="One-sentence headline summary of the main point.")


class RoundSynthesis(BaseModel):
    """Brief neutral synthesis capturing the tension at the end of a round."""

    synthesis_note: str = Field(description="One-sentence summary of the round's key trade-off.")


def _is_tier_configured(client: LLMClient, tier: ModelTier) -> bool:
    try:
        provider = client.get_provider(tier)
    except ProviderError:
        return False
    return bool(provider.is_configured)


def _merge_usage(acc: TokenUsage, nxt: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=acc.prompt_tokens + nxt.prompt_tokens,
        completion_tokens=acc.completion_tokens + nxt.completion_tokens,
        total_tokens=acc.total_tokens + nxt.total_tokens,
    )


def _offline_argument(
    *,
    role: Literal["proponent", "opponent"],
    topic: str,
    round_number: int,
    context: str | None,
) -> DebateArgument:
    ctx_clause = f" Given the context ({context.strip()[:120]})," if context and context.strip() else ""
    if role == "proponent":
        angles = [
            (
                f"In favor of '{topic}':{ctx_clause} adopting this approach accelerates execution speed, "
                "improves consistency through repeatable patterns, and delivers measurable early ROI. "
                "Teams can iterate safely behind guardrails while capturing value immediately.",
                "Faster execution and measurable ROI with controlled risk.",
            ),
            (
                f"Rebutting the opposition on '{topic}': operational risks are manageable through phased rollouts, "
                "automated evaluations, and human-in-the-loop checkpoints. The opportunity cost of standing still "
                "exceeds the bounded cost of disciplined adoption.",
                "Phased rollouts and eval gates mitigate adoption risk.",
            ),
            (
                f"Building on prior rounds for '{topic}': long-term maintainability improves once core abstractions "
                "stabilize, reducing manual toil and freeing engineering capacity for higher-leverage work.",
                "Compounding maintainability and leverage over time.",
            ),
        ]
    else:
        angles = [
            (
                f"Against '{topic}':{ctx_clause} introducing this change adds architectural complexity, "
                "unproven edge-case exposure, and ongoing maintenance overhead. Without strict benchmarks "
                "proving net benefit, the simpler baseline remains safer.",
                "Added complexity and unverified edge cases threaten reliability.",
            ),
            (
                f"Countering the proponent on '{topic}': guardrails and phased rollouts still consume finite "
                "engineering bandwidth and introduce new failure modes. Under ambiguous requirements, premature "
                "commitment risks locking teams into costly rework.",
                "Guardrail overhead and rework risk erode projected gains.",
            ),
            (
                f"Closing critique on '{topic}': hidden lifecycle costs—monitoring, retraining, and incident "
                "response—often dominate initial build time. Evidence from controlled pilots should precede broad adoption.",
                "Lifecycle costs warrant pilot evidence before full rollout.",
            ),
        ]

    arg, claim = angles[(round_number - 1) % len(angles)]
    return DebateArgument(argument=arg, key_claim=claim)


def _offline_synthesis(topic: str, round_number: int) -> str:
    notes = [
        f"Round {round_number} frames '{topic}' as speed and leverage versus complexity and reliability.",
        f"Round {round_number} contrasts phased risk mitigation against hidden bandwidth and rework costs.",
        f"Round {round_number} weighs compounding long-term gains against ongoing lifecycle overhead.",
    ]
    return notes[(round_number - 1) % len(notes)]


def _offline_verdict(topic: str, rounds: list[DebateRound]) -> DebateVerdict:
    pro_words = sum(len(r.proponent_argument.split()) for r in rounds)
    con_words = sum(len(r.opponent_argument.split()) for r in rounds)
    diff = pro_words - con_words
    if abs(diff) <= 10:
        winner: Literal["proponent", "opponent", "draw"] = "draw"
        confidence = 0.62
        verdict_line = "Both sides presented balanced, well-structured trade-offs."
    elif diff > 0:
        winner = "proponent"
        confidence = 0.68
        verdict_line = "The proponent outlined a slightly more actionable path with concrete mitigations."
    else:
        winner = "opponent"
        confidence = 0.68
        verdict_line = "The opponent raised more compelling concerns about complexity and verification."

    return DebateVerdict(
        winner=winner,
        confidence=confidence,
        summary=(
            f"[offline_fallback] After {len(rounds)} round(s) on '{topic}', {verdict_line} "
            "A narrow pilot with clear success metrics is recommended."
        ),
        key_strengths=[
            "Proponent highlighted phased rollouts, eval gates, and compounding leverage.",
            "Opponent surfaced maintenance overhead, edge-case risk, and opportunity costs.",
        ],
        unresolved_risks=[
            "Long-term operational cost depends on real production traffic and failure rates.",
            "Quantitative benchmark evidence is required before full-scale commitment.",
        ],
    )


async def _generate_turn(
    *,
    client: LLMClient,
    tier: ModelTier,
    role: Literal["proponent", "opponent"],
    topic: str,
    round_number: int,
    transcript: str,
    context: str | None,
) -> tuple[DebateArgument, TokenUsage, float]:
    if not _is_tier_configured(client, tier):
        return _offline_argument(role=role, topic=topic, round_number=round_number, context=context), TokenUsage(), 0.0

    stance = "advocate strongly FOR" if role == "proponent" else "critique sharply AGAINST"
    system = (
        f"You are the {role} debater in a rigorous technical debate. Your role is to {stance} "
        "the proposition using clear evidence, addressing the opponent's strongest prior claim. "
        "Keep arguments concise (2-4 sentences)."
    )
    user = (
        f"Topic: {topic}\n"
        f"Round: {round_number}\n"
        f"Context: {context or '(none provided)'}\n\n"
        f"Prior Transcript:\n{transcript or '(opening statement)'}\n\n"
        "Return structured JSON with `argument` and `key_claim`."
    )
    try:
        parsed, resp = await generate_structured(
            client,
            response_model=DebateArgument,
            messages=[
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=user),
            ],
            tier=tier,
            temperature=0.5,
            max_tokens=400,
            max_retries=2,
        )
        return parsed, resp.usage, resp.cost_usd
    except (ProviderError, StructuredOutputError):
        return _offline_argument(role=role, topic=topic, round_number=round_number, context=context), TokenUsage(), 0.0


async def _synthesize_round(
    *,
    client: LLMClient,
    tier: ModelTier,
    topic: str,
    round_number: int,
    pro_arg: str,
    con_arg: str,
) -> tuple[str, TokenUsage, float]:
    if not _is_tier_configured(client, tier):
        return _offline_synthesis(topic, round_number), TokenUsage(), 0.0

    system = "You are a neutral debate moderator summarizing a single round in one concise sentence."
    user = (
        f"Topic: {topic}\nRound {round_number}\n"
        f"Proponent: {pro_arg}\nOpponent: {con_arg}\n"
        "Return JSON with `synthesis_note`."
    )
    try:
        parsed, resp = await generate_structured(
            client,
            response_model=RoundSynthesis,
            messages=[
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=user),
            ],
            tier=tier,
            temperature=0.1,
            max_tokens=160,
            max_retries=2,
        )
        return parsed.synthesis_note, resp.usage, resp.cost_usd
    except (ProviderError, StructuredOutputError):
        return _offline_synthesis(topic, round_number), TokenUsage(), 0.0


async def _render_verdict(
    *,
    client: LLMClient,
    tier: ModelTier,
    topic: str,
    rounds: list[DebateRound],
    context: str | None,
) -> tuple[DebateVerdict, TokenUsage, float]:
    if not _is_tier_configured(client, tier):
        return _offline_verdict(topic, rounds), TokenUsage(), 0.0

    transcript = "\n\n".join(
        f"Round {r.round_number}:\n"
        f"PROPONENT: {r.proponent_argument}\n"
        f"OPPONENT: {r.opponent_argument}\n"
        f"SYNTHESIS: {r.synthesis_note}"
        for r in rounds
    )
    system = (
        "You are an impartial debate judge. Evaluate argument rigor, evidence, rebuttals, "
        "and acknowledged trade-offs. Pick winner from 'proponent', 'opponent', or 'draw', "
        "score confidence from 0.0 to 1.0, write a concise summary, list key_strengths, "
        "and list unresolved_risks."
    )
    user = (
        f"Topic: {topic}\n"
        f"Context: {context or '(none provided)'}\n\n"
        f"Full Debate Transcript:\n{transcript}\n\n"
        "Return structured JSON matching DebateVerdict."
    )
    try:
        verdict, resp = await generate_structured(
            client,
            response_model=DebateVerdict,
            messages=[
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=user),
            ],
            tier=tier,
            temperature=0.1,
            max_tokens=600,
            max_retries=2,
        )
        return verdict, resp.usage, resp.cost_usd
    except (ProviderError, StructuredOutputError):
        return _offline_verdict(topic, rounds), TokenUsage(), 0.0


async def run_debate(
    request: DebateRequest,
    *,
    llm_client: LLMClient | None = None,
) -> DebateResponse:
    """Run a multi-round proponent vs. opponent debate and deliver a judge verdict."""
    start = time.perf_counter()
    client = llm_client or get_llm_client()
    total_usage = TokenUsage()
    total_cost_usd = 0.0
    rounds: list[DebateRound] = []
    transcript_parts: list[str] = []

    for round_number in range(1, request.rounds + 1):
        transcript = "\n\n".join(transcript_parts)
        pro_turn, pro_usage, pro_cost = await _generate_turn(
            client=client,
            tier=request.debater_tier,
            role="proponent",
            topic=request.topic,
            round_number=round_number,
            transcript=transcript,
            context=request.context,
        )
        total_usage = _merge_usage(total_usage, pro_usage)
        total_cost_usd += pro_cost

        con_transcript = "\n\n".join(
            [*transcript_parts, f"Round {round_number} PROPONENT: {pro_turn.argument}"]
        )
        con_turn, con_usage, con_cost = await _generate_turn(
            client=client,
            tier=request.debater_tier,
            role="opponent",
            topic=request.topic,
            round_number=round_number,
            transcript=con_transcript,
            context=request.context,
        )
        total_usage = _merge_usage(total_usage, con_usage)
        total_cost_usd += con_cost

        synthesis_note, syn_usage, syn_cost = await _synthesize_round(
            client=client,
            tier=request.judge_tier,
            topic=request.topic,
            round_number=round_number,
            pro_arg=pro_turn.argument,
            con_arg=con_turn.argument,
        )
        total_usage = _merge_usage(total_usage, syn_usage)
        total_cost_usd += syn_cost

        debate_round = DebateRound(
            round_number=round_number,
            proponent_argument=pro_turn.argument,
            opponent_argument=con_turn.argument,
            synthesis_note=synthesis_note,
        )
        rounds.append(debate_round)
        transcript_parts.append(
            f"Round {round_number} PROPONENT: {pro_turn.argument}\n"
            f"Round {round_number} OPPONENT: {con_turn.argument}\n"
            f"Round {round_number} SYNTHESIS: {synthesis_note}"
        )

    verdict, v_usage, v_cost = await _render_verdict(
        client=client,
        tier=request.judge_tier,
        topic=request.topic,
        rounds=rounds,
        context=request.context,
    )
    total_usage = _merge_usage(total_usage, v_usage)
    total_cost_usd += v_cost

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return DebateResponse(
        topic=request.topic,
        rounds=rounds,
        verdict=verdict,
        usage=total_usage,
        cost_usd=round(total_cost_usd, 8),
        latency_ms=latency_ms,
    )
