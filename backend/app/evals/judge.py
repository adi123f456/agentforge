"""LLM-as-judge evaluator with deterministic lexical fallback.

Scores candidate answers against expected answers and reference contexts using
structured JSON generation (`generate_structured`). When no live LLM provider
is configured for the requested tier (or an upstream call fails), the module
transparently falls back to a deterministic token-overlap scorer and marks the
rationale and metadata with `lexical_fallback`.
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from app.core.schemas import EvalScores, LLMMessage, ModelTier, TokenUsage
from app.llm.base import LLMClient, ProviderError, get_llm_client
from app.llm.structured import StructuredOutputError, generate_structured

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)


class JudgeEvaluation(BaseModel):
    """Structured rubric payload returned by the LLM-as-judge."""

    correctness: float = Field(ge=0.0, le=1.0, description="Factual alignment with expected answer.")
    groundedness: float = Field(
        ge=0.0, le=1.0, description="Degree to which claims are supported by reference context."
    )
    completeness: float = Field(
        ge=0.0, le=1.0, description="Coverage of all key requirements and expected points."
    )
    relevance: float = Field(
        ge=0.0, le=1.0, description="Directness and relevance to the user prompt."
    )
    rationale: str = Field(description="Concise justification citing strengths and gaps.")


class JudgeResult(BaseModel):
    """Normalized judge output combining `EvalScores` with audit metadata."""

    scores: EvalScores
    completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str
    scoring_mode: Literal["llm", "lexical_fallback"]
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


def compute_overall_score(correctness: float, groundedness: float, relevance: float) -> float:
    """Compute weighted overall evaluation score clamped to `[0.0, 1.0]`."""
    raw = 0.40 * correctness + 0.30 * groundedness + 0.30 * relevance
    return round(max(0.0, min(1.0, raw)), 4)


def _tokenize_content(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or tokens


def _overlap_f1(reference: list[str], candidate: list[str]) -> tuple[float, float, float]:
    """Return `(precision, recall, f1)` over unique content token sets."""
    ref_set = set(reference)
    cand_set = set(candidate)
    if not ref_set or not cand_set:
        return 0.0, 0.0, 0.0
    shared = len(ref_set & cand_set)
    precision = shared / len(cand_set)
    recall = shared / len(ref_set)
    if precision + recall == 0.0:
        return 0.0, 0.0, 0.0
    f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def _score_lexical_fallback(
    *,
    question: str,
    expected_output: str,
    actual_output: str,
    context: str | None,
    reason: str,
) -> JudgeResult:
    """Deterministic token-overlap scorer used when no live LLM key is available."""
    start = time.perf_counter()
    cleaned_actual = actual_output.strip()
    if not cleaned_actual:
        return JudgeResult(
            scores=EvalScores(correctness=0.0, groundedness=0.0, relevance=0.0, overall=0.0),
            completeness=0.0,
            rationale=f"[lexical_fallback] Empty answer received ({reason}).",
            scoring_mode="lexical_fallback",
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    actual_tokens = _tokenize_content(cleaned_actual)
    expected_tokens = _tokenize_content(expected_output) if expected_output.strip() else actual_tokens
    question_tokens = _tokenize_content(question)
    ground_source = " ".join(part for part in (context or "", expected_output) if part.strip())
    ground_tokens = _tokenize_content(ground_source) if ground_source else actual_tokens

    exp_precision, exp_recall, exp_f1 = _overlap_f1(expected_tokens, actual_tokens)
    context_tokens = _tokenize_content(context) if (context and context.strip()) else ground_tokens
    ctx_precision, _, _ = _overlap_f1(context_tokens, actual_tokens)
    _, q_recall, _ = _overlap_f1(question_tokens, actual_tokens)

    # Blend F1 and recall so concise accurate answers score well without punishing phrasing.
    correctness = round(max(0.0, min(1.0, 0.65 * exp_f1 + 0.35 * exp_recall)), 4)

    # Groundedness verifies claims appear in context (with expected fallback for phrasing).
    ground_precision, _, _ = _overlap_f1(ground_tokens, actual_tokens)
    groundedness = round(max(0.0, min(1.0, 0.55 * ground_precision + 0.45 * ctx_precision)), 4)

    # Completeness measures recall of expected key concepts.
    completeness = round(max(0.0, min(1.0, 0.80 * exp_recall + 0.20 * exp_precision)), 4)

    # Relevance reflects prompt alignment combined with completeness of the response.
    relevance = round(max(0.0, min(1.0, 0.45 * q_recall + 0.55 * completeness)), 4)

    overall = compute_overall_score(correctness, groundedness, relevance)

    missing_terms = sorted(set(expected_tokens) - set(actual_tokens))
    gap_note = (
        f" Missing key terms: {', '.join(missing_terms[:6])}."
        if missing_terms
        else " Covered all key reference terms."
    )
    rationale = (
        f"[lexical_fallback] Deterministic token-overlap scoring ({reason}). "
        f"Correctness={correctness:.2f}, Groundedness={groundedness:.2f}, "
        f"Completeness={completeness:.2f}, Relevance={relevance:.2f}.{gap_note}"
    )

    return JudgeResult(
        scores=EvalScores(
            correctness=correctness,
            groundedness=groundedness,
            relevance=relevance,
            overall=overall,
        ),
        completeness=completeness,
        rationale=rationale,
        scoring_mode="lexical_fallback",
        latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
    )


def _is_tier_configured(client: LLMClient, tier: ModelTier) -> bool:
    try:
        provider = client.get_provider(tier)
    except ProviderError:
        return False
    return bool(provider.is_configured)


async def evaluate_response(
    *,
    question: str,
    expected_output: str,
    actual_output: str,
    context: str | None = None,
    tier: ModelTier = ModelTier.MID,
    llm_client: LLMClient | None = None,
) -> JudgeResult:
    """Evaluate a candidate response with LLM-as-judge or deterministic fallback."""
    client = llm_client or get_llm_client()
    if not _is_tier_configured(client, tier):
        return _score_lexical_fallback(
            question=question,
            expected_output=expected_output,
            actual_output=actual_output,
            context=context,
            reason=f"no live provider key configured for tier '{tier.value}'",
        )

    system_prompt = (
        "You are an impartial, strict AI evaluation judge. Score the candidate answer "
        "against the expected answer and reference context on correctness, groundedness, "
        "completeness, and relevance from 0.0 to 1.0. Penalize unsupported claims, "
        "hallucinations, missing facts, and evasiveness."
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Reference Context:\n{context or '(none provided)'}\n\n"
        f"Expected Answer:\n{expected_output or '(none provided)'}\n\n"
        f"Candidate Answer:\n{actual_output}\n\n"
        "Return structured JSON scores and a concise rationale."
    )

    start = time.perf_counter()
    try:
        parsed, llm_resp = await generate_structured(
            client,
            response_model=JudgeEvaluation,
            messages=[
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=512,
            max_retries=2,
        )
    except (ProviderError, StructuredOutputError) as exc:
        return _score_lexical_fallback(
            question=question,
            expected_output=expected_output,
            actual_output=actual_output,
            context=context,
            reason=f"judge fallback after {type(exc).__name__}",
        )

    latency_ms = llm_resp.latency_ms or round((time.perf_counter() - start) * 1000.0, 2)
    correctness = round(parsed.correctness, 4)
    groundedness = round(parsed.groundedness, 4)
    completeness = round(parsed.completeness, 4)
    relevance = round(parsed.relevance, 4)
    overall = compute_overall_score(correctness, groundedness, relevance)

    return JudgeResult(
        scores=EvalScores(
            correctness=correctness,
            groundedness=groundedness,
            relevance=relevance,
            overall=overall,
        ),
        completeness=completeness,
        rationale=f"[llm_judge:{llm_resp.provider}/{llm_resp.model}] {parsed.rationale}",
        scoring_mode="llm",
        usage=llm_resp.usage,
        cost_usd=llm_resp.cost_usd,
        latency_ms=latency_ms,
    )
