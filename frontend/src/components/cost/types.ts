/**
 * Local extended types for the Cost & Router dashboard components.
 * Extends canonical contracts from `src/types/api.ts` without modifying shared files.
 */

import type {
  CostSummary,
  ModelTier,
  ProviderHealth,
} from '../../types/api';

export interface RouteRequestPayload {
  prompt: string;
  preferred_tier?: ModelTier | null;
  use_llm_tiebreaker?: boolean;
}

export interface DetailedCostSummary extends CostSummary {
  savings_usd?: number;
  savings_pct?: number;
  days?: number;
}

export interface DetailedProviderHealth extends ProviderHealth {
  total_requests?: number;
  success_count?: number;
  failure_count?: number;
  consecutive_failures?: number;
  failure_rate?: number;
  circuit_open?: boolean;
  last_error_at?: string | null;
}

export function formatUsd(value: number, maxDecimals = 6): string {
  if (!Number.isFinite(value) || value === 0) return '$0.0000';
  if (Math.abs(value) >= 1) return `$${value.toFixed(2)}`;
  if (Math.abs(value) >= 0.01) return `$${value.toFixed(4)}`;
  return `$${value.toFixed(maxDecimals)}`;
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat('en-US').format(Math.round(value));
}

export function tierLabel(tier: ModelTier): string {
  switch (tier) {
    case 'small':
      return 'Small (Groq)';
    case 'mid':
      return 'Mid (NIM)';
    case 'large':
      return 'Large (Claude)';
  }
}

export function tierBadgeClasses(tier: ModelTier): string {
  switch (tier) {
    case 'small':
      return 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300';
    case 'mid':
      return 'border-sky-500/30 bg-sky-500/10 text-sky-300';
    case 'large':
      return 'border-violet-500/30 bg-violet-500/10 text-violet-300';
  }
}

export function providerDisplayName(provider: string): string {
  switch (provider) {
    case 'groq':
      return 'Groq';
    case 'nvidia_nim':
      return 'NVIDIA NIM';
    case 'anthropic':
      return 'Anthropic Claude';
    default:
      return provider;
  }
}
