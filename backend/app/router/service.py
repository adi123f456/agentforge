"""Semantic routing, provider fallback, circuit breaker, and cost tracking service.

Routes prompts across AgentForge's three tiers:
- `easy` (`simple`)  -> `small` (Groq)
- `medium` (`moderate`) -> `mid` (NVIDIA NIM)
- `hard` (`complex`) -> `large` (Anthropic Claude)

Features:
- Honors explicit `preferred_tier` overrides.
- Maintains ordered fallback chains (`large -> mid -> small`,
  `mid -> small -> large`, `small -> mid -> large`).
- Tracks live per-provider health, average latency, failure rate, and
  consecutive-failure circuit breaker state.
- Persists token & USD cost records to the `traces` table via `get_db()` so
  data survives restarts and respects strict per-`user_id` isolation.
- Computes aggregated spend, always-largest-model baseline cost, savings USD,
  savings percentage, and tier/provider breakdowns.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import Field

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    CostEntry,
    CostSummary,
    LLMRequest,
    LLMResponse,
    ModelTier,
    PaginatedResponse,
    ProviderHealth,
    RouteDecision,
    new_id,
    utc_now,
)
from app.llm.base import LLMClient, ProviderError, get_llm_client
from app.router.classifier import DIFFICULTY_TO_TIER, classify_prompt, classify_prompt_deterministic
from app.router.pricing import (
    TIER_DEFAULT_MODELS,
    TIER_TO_PROVIDER,
    calculate_baseline_cost,
    calculate_cost,
    calculate_savings,
    estimate_request_cost,
    get_pricing,
)

# Ordered fallback targets (excluding primary tier) aligned with LLMClient.generate_with_fallback.
FALLBACK_CHAINS: dict[ModelTier, list[ModelTier]] = {
    ModelTier.LARGE: [ModelTier.MID, ModelTier.SMALL],
    ModelTier.MID: [ModelTier.SMALL, ModelTier.LARGE],
    ModelTier.SMALL: [ModelTier.MID, ModelTier.LARGE],
}

_ALL_TIERS: tuple[ModelTier, ...] = (ModelTier.SMALL, ModelTier.MID, ModelTier.LARGE)


class DetailedCostSummary(CostSummary):
    """`CostSummary` extended with explicit `savings_usd`, `savings_pct`, and window metadata."""

    savings_usd: float = Field(default=0.0, ge=0.0)
    savings_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    days: int = Field(default=30, ge=1)


class DetailedProviderHealth(ProviderHealth):
    """`ProviderHealth` extended with live failure metrics and circuit-breaker state."""

    total_requests: int = Field(default=0, ge=0)
    success_count: int = Field(default=0, ge=0)
    failure_count: int = Field(default=0, ge=0)
    consecutive_failures: int = Field(default=0, ge=0)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    circuit_open: bool = False
    last_error_at: str | None = None


class _ProviderStats:
    """Mutable metrics snapshot for a single provider tier."""

    def __init__(self) -> None:
        self.success_count: int = 0
        self.failure_count: int = 0
        self.consecutive_failures: int = 0
        self.latency_samples: list[float] = []
        self.last_error: str | None = None
        self.last_error_at: str | None = None
        self.circuit_opened_monotonic: float | None = None


class ProviderHealthTracker:
    """Thread-safe failure counter and circuit breaker across LLM provider tiers."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        max_latency_samples: int = 50,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(1.0, cooldown_seconds)
        self._max_latency_samples = max(5, max_latency_samples)
        self._lock = threading.Lock()
        self._stats: dict[ModelTier, _ProviderStats] = {
            tier: _ProviderStats() for tier in _ALL_TIERS
        }

    def record_success(self, tier: ModelTier, latency_ms: float) -> None:
        """Record a successful call, reset consecutive failures, and close the circuit."""
        with self._lock:
            stats = self._stats.setdefault(tier, _ProviderStats())
            stats.success_count += 1
            stats.consecutive_failures = 0
            stats.circuit_opened_monotonic = None
            stats.latency_samples.append(max(0.0, float(latency_ms)))
            if len(stats.latency_samples) > self._max_latency_samples:
                stats.latency_samples = stats.latency_samples[-self._max_latency_samples :]

    def record_failure(self, tier: ModelTier, error: str, latency_ms: float | None = None) -> None:
        """Record a provider failure and open the circuit breaker once threshold is hit."""
        with self._lock:
            stats = self._stats.setdefault(tier, _ProviderStats())
            stats.failure_count += 1
            stats.consecutive_failures += 1
            stats.last_error = error[:300]
            stats.last_error_at = utc_now().isoformat()
            if latency_ms is not None and latency_ms >= 0.0:
                stats.latency_samples.append(float(latency_ms))
                if len(stats.latency_samples) > self._max_latency_samples:
                    stats.latency_samples = stats.latency_samples[-self._max_latency_samples :]
            if stats.consecutive_failures >= self.failure_threshold:
                stats.circuit_opened_monotonic = time.monotonic()

    def is_circuit_open(self, tier: ModelTier) -> bool:
        """Return True while the breaker is open and still inside its cooldown window."""
        with self._lock:
            stats = self._stats.get(tier)
            if stats is None or stats.circuit_opened_monotonic is None:
                return False
            elapsed = time.monotonic() - stats.circuit_opened_monotonic
            if elapsed >= self.cooldown_seconds:
                # Half-open probe: allow next request to attempt recovery.
                stats.circuit_opened_monotonic = None
                return False
            return True

    def snapshot(self, llm_client: LLMClient | None = None) -> list[DetailedProviderHealth]:
        """Build live health records for all registered provider tiers."""
        client = llm_client
        results: list[DetailedProviderHealth] = []
        for tier in _ALL_TIERS:
            provider_name = TIER_TO_PROVIDER[tier]
            model_name = TIER_DEFAULT_MODELS[tier]
            configured = False
            if client is not None:
                try:
                    adapter = client.get_provider(tier)
                    provider_name = adapter.provider_name
                    model_name = adapter.default_model
                    configured = adapter.is_configured
                except ProviderError:
                    configured = False

            circuit_open = self.is_circuit_open(tier)
            with self._lock:
                stats = self._stats.setdefault(tier, _ProviderStats())
                total = stats.success_count + stats.failure_count
                failure_rate = round(stats.failure_count / total, 4) if total > 0 else 0.0
                avg_latency = (
                    round(sum(stats.latency_samples) / len(stats.latency_samples), 2)
                    if stats.latency_samples
                    else None
                )
                error = stats.last_error if (circuit_open or stats.consecutive_failures > 0) else None
                results.append(
                    DetailedProviderHealth(
                        provider=provider_name,
                        tier=tier,
                        model=model_name,
                        configured=configured,
                        healthy=configured and not circuit_open,
                        latency_ms=avg_latency,
                        error=error,
                        total_requests=total,
                        success_count=stats.success_count,
                        failure_count=stats.failure_count,
                        consecutive_failures=stats.consecutive_failures,
                        failure_rate=failure_rate,
                        circuit_open=circuit_open,
                        last_error_at=stats.last_error_at,
                    )
                )
        return results

    def reset(self) -> None:
        """Clear all recorded provider metrics and close all circuits."""
        with self._lock:
            self._stats = {tier: _ProviderStats() for tier in _ALL_TIERS}


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str) and raw:
        normalized = raw.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return utc_now()


def _extract_prompt_text(request: LLMRequest) -> str:
    user_parts = [msg.content for msg in request.messages if msg.role == "user"]
    if user_parts:
        return "\n".join(user_parts)
    return "\n".join(msg.content for msg in request.messages)


def _trace_to_cost_entry(row: dict[str, Any]) -> CostEntry | None:
    """Convert a `traces` database row into a `CostEntry` if it carries cost/token data."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    raw_tier = row.get("model_tier")
    prompt_tokens = int(row.get("prompt_tokens") or 0)
    completion_tokens = int(row.get("completion_tokens") or 0)
    total_tokens = int(row.get("total_tokens") or (prompt_tokens + completion_tokens))
    cost_usd = float(row.get("cost_usd") or 0.0)
    is_router_record = meta.get("record_type") == "cost_entry"

    if not is_router_record and total_tokens <= 0 and cost_usd <= 0.0:
        return None
    if raw_tier is None:
        return None

    try:
        tier = ModelTier(str(raw_tier))
    except ValueError:
        return None

    provider = str(row.get("provider") or TIER_TO_PROVIDER[tier])
    model = str(row.get("model") or TIER_DEFAULT_MODELS[tier])
    trace_id = meta.get("trace_id") or row.get("session_id") or row.get("id")

    return CostEntry(
        id=str(row.get("id") or new_id()),
        user_id=str(row.get("user_id") or ""),
        trace_id=str(trace_id) if trace_id else None,
        tier=tier,
        provider=provider,
        model=model,
        prompt_tokens=max(0, prompt_tokens),
        completion_tokens=max(0, completion_tokens),
        total_tokens=max(0, total_tokens),
        cost_usd=max(0.0, cost_usd),
        latency_ms=max(0.0, float(row.get("latency_ms") or 0.0)),
        created_at=_parse_timestamp(row.get("created_at")),
    )


class RouterService:
    """Orchestrates prompt routing, fallback execution, health tracking, and cost logging."""

    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        db: DatabaseBackend | None = None,
        health_tracker: ProviderHealthTracker | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._db = db
        self.health_tracker = health_tracker or ProviderHealthTracker()

    def _get_llm_client(self) -> LLMClient:
        return self._llm_client if self._llm_client is not None else get_llm_client()

    def _get_db(self) -> DatabaseBackend:
        return self._db if self._db is not None else get_db()

    def _resolve_provider_meta(self, tier: ModelTier) -> tuple[str, str]:
        try:
            adapter = self._get_llm_client().get_provider(tier)
            return (adapter.provider_name, adapter.default_model)
        except Exception:
            return (TIER_TO_PROVIDER[tier], TIER_DEFAULT_MODELS[tier])

    def _build_decision(
        self,
        prompt: str,
        *,
        difficulty_result: Any,
        preferred_tier: ModelTier | None,
        expected_completion_ratio: float,
    ) -> RouteDecision:
        target_tier = preferred_tier if preferred_tier is not None else DIFFICULTY_TO_TIER[difficulty_result.difficulty]
        base_fallbacks = list(FALLBACK_CHAINS[target_tier])
        selected_tier = target_tier
        reason_parts: list[str] = []

        if preferred_tier is not None:
            reason_parts.append(
                f"Honored preferred_tier override '{preferred_tier.value}' "
                f"(auto-classified as {difficulty_result.label} / {difficulty_result.difficulty.value})."
            )
            confidence = 1.0
        else:
            reason_parts.append(difficulty_result.rationale)
            confidence = difficulty_result.confidence

        # Promote the first healthy fallback if the primary tier's circuit breaker is open.
        if self.health_tracker.is_circuit_open(selected_tier):
            for candidate in base_fallbacks:
                if not self.health_tracker.is_circuit_open(candidate):
                    reason_parts.append(
                        f"Primary tier '{selected_tier.value}' circuit breaker is open; "
                        f"failing over to '{candidate.value}'."
                    )
                    selected_tier = candidate
                    break

        fallback_chain = [t for t in [target_tier, *base_fallbacks] if t != selected_tier]
        provider, model = self._resolve_provider_meta(selected_tier)
        estimated_cost = estimate_request_cost(
            prompt,
            selected_tier,
            model=model,
            expected_completion_ratio=expected_completion_ratio,
        )

        return RouteDecision(
            difficulty=difficulty_result.difficulty,
            selected_tier=selected_tier,
            provider=provider,
            model=model,
            confidence=confidence,
            estimated_cost_usd=estimated_cost,
            reason=" ".join(reason_parts),
            fallback_chain=fallback_chain,
        )

    def route_prompt_sync(
        self,
        prompt: str,
        *,
        preferred_tier: ModelTier | None = None,
        expected_completion_ratio: float = 0.6,
    ) -> RouteDecision:
        """Synchronous deterministic routing helper."""
        classification = classify_prompt_deterministic(prompt)
        return self._build_decision(
            prompt,
            difficulty_result=classification,
            preferred_tier=preferred_tier,
            expected_completion_ratio=expected_completion_ratio,
        )

    async def route_prompt(
        self,
        prompt: str,
        *,
        preferred_tier: ModelTier | None = None,
        use_llm_tiebreaker: bool = False,
        expected_completion_ratio: float = 0.6,
    ) -> RouteDecision:
        """Classify a prompt and return a `RouteDecision` with fallback chain and cost estimate."""
        client = self._get_llm_client() if use_llm_tiebreaker else None
        classification = await classify_prompt(
            prompt,
            llm_client=client,
            use_llm_tiebreaker=use_llm_tiebreaker and preferred_tier is None,
        )
        return self._build_decision(
            prompt,
            difficulty_result=classification,
            preferred_tier=preferred_tier,
            expected_completion_ratio=expected_completion_ratio,
        )

    async def execute_with_fallback(
        self,
        request: LLMRequest,
        *,
        user_id: str | None = None,
        preferred_tier: ModelTier | None = None,
        use_llm_tiebreaker: bool = False,
        trace_id: str | None = None,
        db: DatabaseBackend | None = None,
    ) -> tuple[LLMResponse, RouteDecision]:
        """Route and execute an `LLMRequest` across its fallback chain with health tracking.

        When `user_id` is supplied, persists the resulting token usage and USD cost
        record to the `traces` table so spend analytics survive restarts.
        """
        prompt_text = _extract_prompt_text(request)
        decision = await self.route_prompt(
            prompt_text,
            preferred_tier=preferred_tier,
            use_llm_tiebreaker=use_llm_tiebreaker,
        )
        client = self._get_llm_client()
        ordered_tiers = [decision.selected_tier, *decision.fallback_chain]

        # Prefer closed-circuit tiers first; fall back to open ones only as a last resort.
        closed = [t for t in ordered_tiers if not self.health_tracker.is_circuit_open(t)]
        candidates = closed if closed else ordered_tiers

        errors: list[str] = []
        last_error: ProviderError | None = None

        for tier in candidates:
            try:
                adapter = client.get_provider(tier)
            except ProviderError as exc:
                errors.append(f"{tier.value}: {exc}")
                last_error = exc
                continue

            if not adapter.is_configured:
                errors.append(f"{tier.value} ({adapter.provider_name}): not configured")
                continue

            tier_req = request.model_copy(update={"tier": tier})
            # Clear model_override when falling back to a different tier so vendor model matches.
            if tier != decision.selected_tier:
                tier_req = tier_req.model_copy(update={"model_override": None})

            started = time.perf_counter()
            try:
                response = await adapter.generate(tier_req)
            except ProviderError as exc:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                self.health_tracker.record_failure(tier, str(exc), latency_ms=elapsed_ms)
                errors.append(f"{tier.value} ({adapter.provider_name}): {exc}")
                last_error = exc
                continue

            self.health_tracker.record_success(tier, response.latency_ms)

            # Update decision if execution fell back to another tier.
            if tier != decision.selected_tier:
                remaining = [t for t in ordered_tiers if t != tier]
                decision = decision.model_copy(
                    update={
                        "selected_tier": tier,
                        "provider": response.provider,
                        "model": response.model,
                        "fallback_chain": remaining,
                        "reason": (
                            f"{decision.reason} Fallback succeeded on '{tier.value}' "
                            f"({response.provider}) after: {'; '.join(errors)}."
                        ),
                    }
                )

            if user_id:
                await self.record_cost(
                    user_id=user_id,
                    tier=response.tier,
                    provider=response.provider,
                    model=response.model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    cost_usd=response.cost_usd,
                    latency_ms=response.latency_ms,
                    trace_id=trace_id,
                    input_summary=prompt_text[:200],
                    db=db,
                )

            return (response, decision)

        if last_error is not None:
            raise ProviderError(
                f"All providers failed across fallback chain {[t.value for t in ordered_tiers]}: "
                + "; ".join(errors),
                provider="router",
                status_code=last_error.status_code,
                retryable=True,
                details="; ".join(errors),
            ) from last_error

        raise ProviderError(
            f"No configured provider available for fallback chain {[t.value for t in ordered_tiers]}.",
            provider="router",
            retryable=False,
            details="; ".join(errors),
        )

    async def record_cost(
        self,
        user_id: str,
        *,
        tier: ModelTier,
        provider: str | None = None,
        model: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        cost_usd: float | None = None,
        latency_ms: float = 0.0,
        trace_id: str | None = None,
        input_summary: str = "",
        created_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        db: DatabaseBackend | None = None,
    ) -> CostEntry:
        """Persist a per-request token & USD cost record in the `traces` table."""
        target_db = db if db is not None else self._get_db()
        pricing = get_pricing(model=model, tier=tier)
        resolved_provider = provider or pricing.provider
        resolved_model = model or pricing.model

        safe_prompt = max(0, int(prompt_tokens))
        safe_completion = max(0, int(completion_tokens))
        resolved_total = (
            max(0, int(total_tokens))
            if total_tokens is not None
            else safe_prompt + safe_completion
        )
        resolved_cost = (
            round(max(0.0, float(cost_usd)), 8)
            if cost_usd is not None
            else calculate_cost(safe_prompt, safe_completion, model=resolved_model, tier=tier)
        )
        baseline_cost = calculate_baseline_cost(safe_prompt, safe_completion)
        timestamp = created_at or utc_now()
        entry_id = new_id()
        resolved_trace_id = trace_id or entry_id

        trace_payload: dict[str, Any] = {
            "id": entry_id,
            "user_id": user_id,
            "name": f"router:{resolved_provider}:{tier.value}",
            "session_id": resolved_trace_id,
            "input_summary": input_summary[:300],
            "output_summary": "",
            "status": "ok",
            "model_tier": tier.value,
            "provider": resolved_provider,
            "model": resolved_model,
            "prompt_tokens": safe_prompt,
            "completion_tokens": safe_completion,
            "total_tokens": resolved_total,
            "cost_usd": resolved_cost,
            "latency_ms": round(max(0.0, float(latency_ms)), 2),
            "spans": [],
            "metadata": {
                **(metadata or {}),
                "record_type": "cost_entry",
                "trace_id": resolved_trace_id,
                "baseline_large_cost_usd": baseline_cost,
            },
            "created_at": timestamp.isoformat(),
        }
        stored = await target_db.insert("traces", user_id, trace_payload)
        entry = _trace_to_cost_entry(stored)
        if entry is not None:
            return entry
        return CostEntry(
            id=entry_id,
            user_id=user_id,
            trace_id=resolved_trace_id,
            tier=tier,
            provider=resolved_provider,
            model=resolved_model,
            prompt_tokens=safe_prompt,
            completion_tokens=safe_completion,
            total_tokens=resolved_total,
            cost_usd=resolved_cost,
            latency_ms=round(max(0.0, float(latency_ms)), 2),
            created_at=timestamp,
        )

    async def _fetch_cost_entries(
        self,
        user_id: str,
        *,
        days: int | None = None,
        db: DatabaseBackend | None = None,
    ) -> list[CostEntry]:
        target_db = db if db is not None else self._get_db()
        rows = await target_db.list(
            "traces",
            user_id,
            limit=5000,
            offset=0,
            order_by="created_at",
            descending=True,
        )
        cutoff = (
            utc_now() - timedelta(days=days)
            if days is not None and days > 0
            else None
        )
        entries: list[CostEntry] = []
        for row in rows:
            entry = _trace_to_cost_entry(row)
            if entry is None:
                continue
            if cutoff is not None and entry.created_at < cutoff:
                continue
            entries.append(entry)
        return entries

    async def list_costs(
        self,
        user_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
        days: int | None = None,
        db: DatabaseBackend | None = None,
    ) -> PaginatedResponse[CostEntry]:
        """Return paginated cost log entries isolated to `user_id`."""
        entries = await self._fetch_cost_entries(user_id, days=days, db=db)
        total = len(entries)
        sliced = entries[offset : offset + limit]
        return PaginatedResponse[CostEntry](
            items=sliced,
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_cost_summary(
        self,
        user_id: str,
        *,
        days: int = 30,
        db: DatabaseBackend | None = None,
    ) -> DetailedCostSummary:
        """Aggregate spend, baseline cost, savings, and tier/provider breakdowns for `user_id`."""
        entries = await self._fetch_cost_entries(user_id, days=days, db=db)
        total_requests = len(entries)
        total_tokens = 0
        total_cost_usd = 0.0
        baseline_large_cost_usd = 0.0
        by_tier: dict[str, float] = {}
        by_provider: dict[str, float] = {}
        requests_by_tier: dict[str, int] = {}

        for entry in entries:
            total_tokens += entry.total_tokens
            total_cost_usd += entry.cost_usd
            if entry.prompt_tokens > 0 or entry.completion_tokens > 0:
                baseline_large_cost_usd += calculate_baseline_cost(
                    entry.prompt_tokens,
                    entry.completion_tokens,
                )
            elif entry.total_tokens > 0:
                # Approximate 60/40 split if only total tokens were recorded.
                approx_in = round(entry.total_tokens * 0.6)
                approx_out = entry.total_tokens - approx_in
                baseline_large_cost_usd += calculate_baseline_cost(approx_in, approx_out)

            tier_key = entry.tier.value
            by_tier[tier_key] = by_tier.get(tier_key, 0.0) + entry.cost_usd
            by_provider[entry.provider] = by_provider.get(entry.provider, 0.0) + entry.cost_usd
            requests_by_tier[tier_key] = requests_by_tier.get(tier_key, 0) + 1

        total_cost_rounded = round(total_cost_usd, 8)
        baseline_rounded = round(baseline_large_cost_usd, 8)
        savings_usd, savings_pct = calculate_savings(total_cost_rounded, baseline_rounded)

        return DetailedCostSummary(
            total_requests=total_requests,
            total_tokens=total_tokens,
            total_cost_usd=total_cost_rounded,
            baseline_large_cost_usd=baseline_rounded,
            estimated_savings_usd=savings_usd,
            savings_usd=savings_usd,
            savings_pct=savings_pct,
            days=days,
            by_tier={k: round(v, 8) for k, v in sorted(by_tier.items())},
            by_provider={k: round(v, 8) for k, v in sorted(by_provider.items())},
            requests_by_tier=dict(sorted(requests_by_tier.items())),
        )

    def get_providers_health(self) -> list[DetailedProviderHealth]:
        """Return live provider availability, latency, failure rate, and breaker status."""
        return self.health_tracker.snapshot(self._get_llm_client())


_router_service_instance: RouterService | None = None


def get_router_service() -> RouterService:
    """Return the singleton `RouterService` instance."""
    global _router_service_instance
    if _router_service_instance is None:
        _router_service_instance = RouterService()
    return _router_service_instance


def reset_router_service(service: RouterService | None = None) -> None:
    """Reset or inject the singleton `RouterService` (primarily for tests)."""
    global _router_service_instance
    _router_service_instance = service
