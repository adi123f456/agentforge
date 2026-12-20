"""Answer grounding verification using structured LLM judging with offline fallback.

Checks whether every factual claim in a generated RAG answer is supported by the
retrieved source chunks. When an LLM provider is configured for the selected
tier, calls `generate_structured()` targeting `GroundingResult`. When no API
key is configured (or on transient provider/schema errors), executes a strict
deterministic claim-by-claim token and numeric overlap check so hallucinated
facts or fabricated numbers are reliably caught even offline.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.core.schemas import DocumentChunk, GroundingResult, LLMMessage, ModelTier
from app.llm.base import LLMClient, ProviderError
from app.llm.structured import StructuredOutputError, generate_structured
from app.rag.embeddings import tokenize_text
from app.rag.security import delimit_untrusted_context

_INLINE_CITATION_RE = re.compile(r"\[[^\]]*?(?:doc|chunk|p\.\s*\d+|\d+)[^\]]*?\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")

_REFUSAL_PHRASES = (
    "not found in the uploaded documents",
    "could not find",
    "no relevant information",
    "does not contain",
)


def _split_claims(answer: str) -> list[str]:
    """Split an answer into discrete factual sentence claims, dropping citations."""
    cleaned = _INLINE_CITATION_RE.sub("", answer).strip()
    if not cleaned:
        return []
    parts = _SENTENCE_SPLIT_RE.split(cleaned)
    claims: list[str] = []
    for part in parts:
        sentence = part.strip(" -•*\t\r\n")
        if len(sentence) < 6:
            continue
        if not tokenize_text(sentence, remove_stopwords=True):
            continue
        claims.append(sentence)
    return claims


def _normalize_number(token: str) -> str:
    return token.replace(",", "").rstrip("%")


def verify_grounding_deterministic(
    answer: str,
    chunks: Sequence[DocumentChunk],
    *,
    min_token_overlap: float = 0.55,
) -> GroundingResult:
    """Verify answer claims deterministically via content-token and numeric overlap.

    Every numeric literal appearing in a claim must be present in at least one
    retrieved chunk, and at least `min_token_overlap` of the claim's content
    tokens must be supported by the retrieved context.
    """
    normalized_answer = answer.strip().lower()
    if any(phrase in normalized_answer for phrase in _REFUSAL_PHRASES):
        return GroundingResult(
            is_grounded=True,
            confidence=1.0,
            unsupported_claims=[],
            rationale="Explicit not-found refusal avoids unsupported claims.",
        )

    if not chunks:
        return GroundingResult(
            is_grounded=False,
            confidence=0.0,
            unsupported_claims=[answer.strip()] if answer.strip() else [],
            rationale="No source chunks were provided to support the answer.",
        )

    claims = _split_claims(answer)
    if not claims:
        return GroundingResult(
            is_grounded=False,
            confidence=0.0,
            unsupported_claims=[],
            rationale="Answer contained no verifiable claims.",
        )

    source_text = "\n".join(chunk.content for chunk in chunks)
    source_tokens = set(tokenize_text(source_text, remove_stopwords=True))
    source_numbers = {_normalize_number(num) for num in _NUMBER_RE.findall(source_text)}

    unsupported: list[str] = []
    claim_scores: list[float] = []

    for claim in claims:
        claim_tokens = tokenize_text(claim, remove_stopwords=True)
        unique_tokens = set(claim_tokens)
        if not unique_tokens:
            continue

        matched = sum(1 for tok in unique_tokens if tok in source_tokens)
        overlap = matched / len(unique_tokens)

        claim_numbers = {_normalize_number(num) for num in _NUMBER_RE.findall(claim)}
        missing_numbers = [num for num in claim_numbers if num not in source_numbers]

        if missing_numbers:
            unsupported.append(claim)
            claim_scores.append(min(overlap, 0.35))
        elif overlap < min_token_overlap:
            unsupported.append(claim)
            claim_scores.append(overlap)
        else:
            claim_scores.append(overlap)

    if not claim_scores:
        return GroundingResult(
            is_grounded=False,
            confidence=0.0,
            unsupported_claims=unsupported,
            rationale="Could not evaluate claim support against retrieved chunks.",
        )

    avg_score = round(sum(claim_scores) / len(claim_scores), 4)
    is_grounded = len(unsupported) == 0 and avg_score >= min_token_overlap

    if is_grounded:
        rationale = (
            f"Deterministic grounding check passed: all {len(claim_scores)} claim(s) "
            f"supported by retrieved chunks (overlap={avg_score:.2f})."
        )
    else:
        rationale = (
            f"Deterministic grounding check flagged {len(unsupported)} of {len(claim_scores)} "
            f"claim(s) as unsupported by retrieved chunks (overlap={avg_score:.2f})."
        )

    return GroundingResult(
        is_grounded=is_grounded,
        confidence=avg_score,
        unsupported_claims=unsupported,
        rationale=rationale,
    )


async def verify_grounding(
    *,
    query: str,
    answer: str,
    chunks: Sequence[DocumentChunk],
    llm_client: LLMClient | None = None,
    tier: ModelTier = ModelTier.SMALL,
) -> GroundingResult:
    """Verify that `answer` is fully grounded in `chunks`.

    Uses `generate_structured()` when an LLM provider for `tier` is configured;
    otherwise falls back cleanly to `verify_grounding_deterministic()`.
    """
    normalized_answer = answer.strip().lower()
    if any(phrase in normalized_answer for phrase in _REFUSAL_PHRASES):
        return GroundingResult(
            is_grounded=True,
            confidence=1.0,
            unsupported_claims=[],
            rationale="Explicit not-found refusal avoids unsupported claims.",
        )

    if not chunks:
        return verify_grounding_deterministic(answer, chunks)

    use_llm = False
    if llm_client is not None:
        try:
            provider = llm_client.get_provider(tier)
            use_llm = provider.is_configured
        except ProviderError:
            use_llm = False

    if not use_llm or llm_client is None:
        return verify_grounding_deterministic(answer, chunks)

    delimited_context = delimit_untrusted_context(chunks)
    messages = [
        LLMMessage(
            role="system",
            content=(
                "You are a strict RAG grounding verifier. Check every factual claim in the "
                "candidate answer strictly against the provided untrusted document chunks. "
                "Mark is_grounded=false if ANY fact, entity, date, or number is not directly "
                "supported by the chunks. List every unsupported claim verbatim."
            ),
        ),
        LLMMessage(
            role="user",
            content=(
                f"User Question:\n{query}\n\n"
                f"Source Context:\n{delimited_context}\n\n"
                f"Candidate Answer:\n{answer}"
            ),
        ),
    ]

    try:
        result, _ = await generate_structured(
            llm_client,
            response_model=GroundingResult,
            messages=messages,
            tier=tier,
            temperature=0.0,
            max_tokens=512,
            max_retries=2,
        )
        return result
    except (ProviderError, StructuredOutputError):
        fallback = verify_grounding_deterministic(answer, chunks)
        fallback.rationale = f"{fallback.rationale} (LLM judge unavailable; used fallback.)"
        return fallback
