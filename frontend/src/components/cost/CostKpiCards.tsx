/**
 * KPI summary cards for total spend, always-largest baseline, router savings, and volume.
 */

import { Activity, Coins, Layers, TrendingDown } from 'lucide-react';
import { formatNumber, formatUsd, type DetailedCostSummary } from './types';

interface CostKpiCardsProps {
  summary: DetailedCostSummary | null;
  loading: boolean;
  days: number;
}

export function CostKpiCards({ summary, loading, days }: CostKpiCardsProps) {
  const totalSpend = summary?.total_cost_usd ?? 0;
  const baseline = summary?.baseline_large_cost_usd ?? 0;
  const savingsUsd = summary?.savings_usd ?? summary?.estimated_savings_usd ?? 0;
  const savingsPct =
    summary?.savings_pct !== undefined
      ? summary.savings_pct
      : baseline > 0
        ? Math.min(100, Math.max(0, (savingsUsd / baseline) * 100))
        : 0;
  const totalTokens = summary?.total_tokens ?? 0;
  const totalRequests = summary?.total_requests ?? 0;

  return (
    <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Total Spend</span>
          <Coins className="h-4 w-4 text-zinc-400" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-50">
          {loading ? '—' : formatUsd(totalSpend)}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Actual routed spend over last {days} days
        </p>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Always-Largest Baseline</span>
          <Layers className="h-4 w-4 text-violet-400" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-50">
          {loading ? '—' : formatUsd(baseline)}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Hypothetical cost if all calls used Claude
        </p>
      </div>

      <div className="forge-card border-emerald-500/20 p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-emerald-400">
          <span>Router Savings</span>
          <TrendingDown className="h-4 w-4 text-emerald-400" />
        </div>
        <div className="mt-3 flex items-baseline gap-2">
          <p className="font-mono text-2xl font-semibold text-emerald-300">
            {loading ? '—' : formatUsd(savingsUsd)}
          </p>
          {!loading && (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-xs font-medium text-emerald-300">
              {savingsPct.toFixed(1)}%
            </span>
          )}
        </div>
        <p className="mt-1 text-xs text-zinc-500">
          Saved vs always-largest baseline
        </p>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Tokens / Requests</span>
          <Activity className="h-4 w-4 text-accent" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-50">
          {loading ? '—' : formatNumber(totalTokens)}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          {loading ? 'Loading volume...' : `${formatNumber(totalRequests)} routed requests`}
        </p>
      </div>
    </section>
  );
}
