"""Prompt difficulty classifier for AgentForge's semantic/cost router.

Combines fast deterministic heuristic signals (token/character length, code and
architecture complexity keywords, multi-step/reasoning cues, structured JSON/schema
requirements, math/quantitative cues, and tool-use indicators) with an optional
LLM tie-breaker when the deterministic score lands near a tier boundary.

Maps human-friendly difficulty buckets (`easy` / `medium` / `hard`) onto the
canonical Stage 0 `DifficultyLevel` enum (`simple` / `moderate` / `complex`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.core.schemas import DifficultyLevel, LLMMessage, ModelTier
from app.llm.base import LLMClient
from app.llm.structured import generate_structured
from app.router.pricing import estimate_tokens

DifficultyLabel = Literal["easy", "medium", "hard"]

DIFFICULTY_TO_LABEL: dict[DifficultyLevel, DifficultyLabel] = {
    DifficultyLevel.SIMPLE: "easy",
    DifficultyLevel.MODERATE: "medium",
    DifficultyLevel.COMPLEX: "hard",
}

DIFFICULTY_TO_TIER: dict[DifficultyLevel, ModelTier] = {
    DifficultyLevel.SIMPLE: ModelTier.SMALL,
    DifficultyLevel.MODERATE: ModelTier.MID,
    DifficultyLevel.COMPLEX: ModelTier.LARGE,
}

# Thresholds over normalized complexity score [0.0, 1.0].
MEDIUM_THRESHOLD = 0.30
HARD_THRESHOLD = 0.62

# Ambiguous boundary bands eligible for optional LLM tie-breaking.
_AMBIGUOUS_BANDS: tuple[tuple[float, float], ...] = (
    (0.24, 0.37),
    (0.55, 0.69),
)

_HIGH_COMPLEXITY_KEYWORDS: tuple[str, ...] = (
    "architecture",
    "system design",
    "distributed",
    "microservice",
    "concurrency",
    "deadlock",
    "race condition",
    "consensus",
    "raft",
    "paxos",
    "threat model",
    "security audit",
    "vulnerability",
    "root cause",
    "postmortem",
    "trade-off",
    "tradeoff",
    "refactor",
    "migration strategy",
    "end-to-end",
    "formal proof",
    "theorem",
    "prove that",
    "derive ",
    "optimize",
    "big-o",
    "time complexity",
    "space complexity",
    "dynamic programming",
    "multi-agent",
    "synthesize",
    "evaluate",
    "critique",
)

_MODERATE_KEYWORDS: tuple[str, ...] = (
    "explain",
    "compare",
    "contrast",
    "analyze",
    "analyse",
    "difference between",
    "pros and cons",
    "implement",
    "write a function",
    "write a script",
    "debug",
    "fix the bug",
    "review",
    "summarize",
    "outline",
    "plan",
    "draft",
    "design",
    "workflow",
    "pipeline",
    "query",
    "database",
    "api",
    "regex",
    "test case",
    "unit test",
)

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"```[\s\S]*?```"),
    re.compile(r"\b(def|async def|class|function|interface|struct|impl)\s+\w+"),
    re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE TABLE|ALTER TABLE|JOIN)\b", re.IGNORECASE),
    re.compile(r"\b(Traceback \(most recent call last\)|Exception|TypeError|SyntaxError|NullPointer)\b"),
    re.compile(r"\b(import|from)\s+[\w.]+\s+import\b"),
)

_JSON_SCHEMA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bjson\s*schema\b", re.IGNORECASE),
    re.compile(r"\bstrict\s+json\b", re.IGNORECASE),
    re.compile(r"\bpydantic\b", re.IGNORECASE),
    re.compile(r"\bstructured\s+output\b", re.IGNORECASE),
    re.compile(r"\breturn\s+(?:only\s+)?json\b", re.IGNORECASE),
    re.compile(r'\{[^{}]*"[^"]+"\s*:[^{}]*\}'),
)

_MATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(integral|derivative|eigenvalue|matrix|bayesian|probability|variance|regression|gradient|lagrangian)\b", re.IGNORECASE),
    re.compile(r"\bO\([n1logk\s\^*+]+\)"),
    re.compile(r"[=+\-*/^]{1}\s*\d+[\s+\-*/^=]+\d+"),
    re.compile(r"[∑∫∂√≈≤≥≠λμσ]"),
)

_MULTISTEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bstep[\s-]by[\s-]step\b", re.IGNORECASE),
    re.compile(r"\bmulti[\s-]step\b", re.IGNORECASE),
    re.compile(r"\bfirst\b.*\bthen\b.*\b(finally|after that|lastly)\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"(?:^|\n)\s*\d+[.)]\s+\S+", re.MULTILINE),
    re.compile(r"\bchain[\s-]of[\s-]thought\b", re.IGNORECASE),
)

_TOOL_USE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(tool[\s_-]?call|function[\s_-]?call|mcp|webhook|api call)\b", re.IGNORECASE),
    re.compile(r"\b(web search|search the web|query the database|run sql|execute code|calculator)\b", re.IGNORECASE),
    re.compile(r"\b(browse|fetch url|call endpoint|trigger workflow)\b", re.IGNORECASE),
)

_SIMPLE_PREFIX_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|bye|good morning|good evening|what is|who is|when was|where is|define|translate|spell|yes or no)\b",
    re.IGNORECASE,
)


class _LLMTieBreakerDecision(BaseModel):
    """Schema requested from the small tier LLM when resolving borderline prompts."""

    difficulty: Literal["easy", "medium", "hard"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=3, max_length=240)


@dataclass
class ClassificationResult:
    """Output of prompt difficulty classification."""

    difficulty: DifficultyLevel
    label: DifficultyLabel
    score: float
    confidence: float
    rationale: str
    signals: list[str] = field(default_factory=list)
    estimated_tokens: int = 0
    used_llm_tiebreaker: bool = False


def _score_to_difficulty(score: float) -> DifficultyLevel:
    if score >= HARD_THRESHOLD:
        return DifficultyLevel.COMPLEX
    if score >= MEDIUM_THRESHOLD:
        return DifficultyLevel.MODERATE
    return DifficultyLevel.SIMPLE


def _is_ambiguous(score: float) -> bool:
    return any(low <= score <= high for low, high in _AMBIGUOUS_BANDS)


def _compute_confidence(score: float) -> float:
    """Compute higher confidence further away from decision boundaries."""
    dist_medium = abs(score - MEDIUM_THRESHOLD)
    dist_hard = abs(score - HARD_THRESHOLD)
    min_dist = min(dist_medium, dist_hard)
    raw = 0.55 + min(min_dist / 0.35, 1.0) * 0.42
    return round(min(0.97, max(0.50, raw)), 2)


def classify_prompt_deterministic(prompt: str) -> ClassificationResult:
    """Score prompt complexity using fast deterministic signals only."""
    text = prompt.strip()
    lower = text.lower()
    char_len = len(text)
    tok_count = estimate_tokens(text)

    score = 0.0
    signals: list[str] = []

    # 1. Length / token volume signals
    if tok_count <= 20:
        score += 0.04
        signals.append(f"short prompt (~{tok_count} tokens)")
    elif tok_count <= 80:
        score += 0.16
        signals.append(f"moderate length (~{tok_count} tokens)")
    elif tok_count <= 250:
        score += 0.28
        signals.append(f"long prompt (~{tok_count} tokens)")
    else:
        score += 0.40
        signals.append(f"very long prompt (~{tok_count} tokens, {char_len} chars)")

    # 2. High-complexity architecture / reasoning keywords
    high_hits = [kw for kw in _HIGH_COMPLEXITY_KEYWORDS if kw in lower]
    if high_hits:
        boost = min(0.54, 0.24 + 0.09 * (len(high_hits) - 1))
        score += boost
        preview = ", ".join(high_hits[:3])
        signals.append(f"high-complexity keywords ({preview})")

    # 3. Moderate analytical / coding keywords
    mod_hits = [kw for kw in _MODERATE_KEYWORDS if kw in lower]
    if mod_hits:
        boost = min(0.24, 0.12 + 0.04 * (len(mod_hits) - 1))
        score += boost
        preview = ", ".join(mod_hits[:3])
        signals.append(f"analytical keywords ({preview})")

    # 4. Code & debugging complexity
    code_hits = sum(1 for pat in _CODE_PATTERNS if pat.search(text))
    if code_hits:
        score += min(0.28, 0.14 + 0.07 * (code_hits - 1))
        signals.append(f"code/SQL/traceback indicators ({code_hits})")

    # 5. Structured JSON / schema complexity
    json_hits = sum(1 for pat in _JSON_SCHEMA_PATTERNS if pat.search(text))
    if json_hits:
        score += min(0.20, 0.10 + 0.05 * (json_hits - 1))
        signals.append("structured JSON/schema requirement")

    # 6. Math / quantitative complexity
    math_hits = sum(1 for pat in _MATH_PATTERNS if pat.search(text))
    if math_hits:
        score += min(0.25, 0.14 + 0.06 * (math_hits - 1))
        signals.append("mathematical/quantitative reasoning")

    # 7. Multi-step instructions & multiple questions
    step_hits = len(re.findall(r"(?:^|\n)\s*\d+[.)]\s+\S+", text))
    multistep_flag = any(pat.search(text) for pat in _MULTISTEP_PATTERNS)
    question_count = text.count("?")
    if multistep_flag or step_hits >= 3:
        score += 0.18 if step_hits >= 3 else 0.12
        signals.append("multi-step task structure")
    if question_count >= 3:
        score += 0.10
        signals.append(f"multiple sub-questions ({question_count})")

    # 8. Tool-use indicators
    tool_hits = sum(1 for pat in _TOOL_USE_PATTERNS if pat.search(text))
    if tool_hits:
        score += min(0.18, 0.10 + 0.04 * (tool_hits - 1))
        signals.append("tool-use/workflow indicator")

    # 9. Simple-prompt damping when no complex signals are present
    if (
        tok_count <= 22
        and not high_hits
        and not code_hits
        and not math_hits
        and not json_hits
        and not multistep_flag
        and not tool_hits
        and _SIMPLE_PREFIX_RE.search(text)
    ):
        score = max(0.02, score - 0.10)
        signals.append("simple factual/greeting pattern")

    clamped = round(min(1.0, max(0.0, score)), 3)
    difficulty = _score_to_difficulty(clamped)
    label = DIFFICULTY_TO_LABEL[difficulty]
    confidence = _compute_confidence(clamped)
    signal_summary = "; ".join(signals) if signals else "baseline prompt characteristics"
    rationale = (
        f"Classified as {label} ({difficulty.value}, score={clamped:.2f}): {signal_summary}."
    )

    return ClassificationResult(
        difficulty=difficulty,
        label=label,
        score=clamped,
        confidence=confidence,
        rationale=rationale,
        signals=signals,
        estimated_tokens=tok_count,
        used_llm_tiebreaker=False,
    )


async def classify_prompt(
    prompt: str,
    *,
    llm_client: LLMClient | None = None,
    use_llm_tiebreaker: bool = False,
) -> ClassificationResult:
    """Classify prompt difficulty, optionally calling the small tier LLM to break ties."""
    result = classify_prompt_deterministic(prompt)
    if not use_llm_tiebreaker or llm_client is None or not _is_ambiguous(result.score):
        return result

    try:
        provider = llm_client.get_provider(ModelTier.SMALL)
        if not provider.is_configured:
            return result
    except Exception:
        return result

    label_to_diff: dict[DifficultyLabel, DifficultyLevel] = {
        "easy": DifficultyLevel.SIMPLE,
        "medium": DifficultyLevel.MODERATE,
        "hard": DifficultyLevel.COMPLEX,
    }
    try:
        decision, _ = await generate_structured(
            llm_client,
            response_model=_LLMTieBreakerDecision,
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "Classify the user prompt complexity for LLM routing:\n"
                        "- easy: greetings, short facts, simple rewrites or definitions\n"
                        "- medium: explanations, comparisons, small coding or analysis tasks\n"
                        "- hard: architecture design, deep debugging, formal reasoning, multi-step synthesis"
                    ),
                ),
                LLMMessage(role="user", content=prompt[:2000]),
            ],
            tier=ModelTier.SMALL,
            temperature=0.0,
            max_tokens=160,
            max_retries=1,
        )
        resolved = label_to_diff[decision.difficulty]
        return ClassificationResult(
            difficulty=resolved,
            label=decision.difficulty,
            score=result.score,
            confidence=round(decision.confidence, 2),
            rationale=(
                f"LLM tie-breaker classified as {decision.difficulty} ({resolved.value}) "
                f"from borderline score={result.score:.2f}: {decision.rationale}"
            ),
            signals=[*result.signals, "llm_tiebreaker"],
            estimated_tokens=result.estimated_tokens,
            used_llm_tiebreaker=True,
        )
    except Exception:
        # Never block routing when an optional tie-breaker fails or times out.
        return result
