/**
 * SVG and Tailwind breakdown charts displaying USD spend and request distribution
 * by model tier (`small`, `mid`, `large`) and upstream provider.
 */

import { BarChart3, PieChart } from 'lucide-react';
import {
  formatNumber,
  formatUsd,
  providerDisplayName,
  type DetailedCostSummary,
} from './types';

interface SpendChartsProps {
  summary: DetailedCostSummary | null;
}

const TIER_ORDER = ['small', 'mid', 'large'] as const;

const TIER_COLORS: Record<string, { bar: string; stroke: string; dot: string; label: string }> = {
  small: {
    bar: 'bg-emerald-500',
    stroke: '#10b981',
    dot: 'bg-emerald-400',
    label: 'Small (Groq)',
  },
  mid: {
    bar: 'bg-sky-500',
    stroke: '#0ea5e9',
    dot: 'bg-sky-400',
    label: 'Mid (NIM)',
  },
  large: {
    bar: 'bg-violet-500',
    stroke: '#8b5cf6',
    dot: 'bg-violet-400',
    label: 'Large (Claude)',
  },
};

const PROVIDER_COLORS: Record<string, string> = {
  groq: 'bg-emerald-500',
  nvidia_nim: 'bg-sky-500',
  anthropic: 'bg-violet-500',
};

function TierDonutSvg({ requestsByTier }: { requestsByTier: Record<string, number> }) {
  const total = TIER_ORDER.reduce((acc, tier) => acc + (requestsByTier[tier] ?? 0), 0);
  const radius = 44;
  const circumference = 2 * Math.PI * radius;

  if (total === 0) {
    return (
      <div className="flex h-32 w-32 items-center justify-center rounded-full border border-dashed border-zinc-800 text-xs text-zinc-500">
        No data
      </div>
    );
  }

  let offset = 0;
  return (
    <svg viewBox="0 0 120 120" className="h-32 w-32 shrink-0 -rotate-90" aria-label="Requests by tier donut chart">
      <circle cx="60" cy="60" r={radius} fill="none" stroke="#1b1b23" strokeWidth="14" />
      {TIER_ORDER.map((tier) => {
        const count = requestsByTier[tier] ?? 0;
        if (count <= 0) return null;
        const fraction = count / total;
        const dash = fraction * circumference;
        const segment = (
          <circle
            key={tier}
            cx="60"
            cy="60"
            r={radius}
            fill="none"
            stroke={TIER_COLORS[tier].stroke}
            strokeWidth="14"
            strokeDasharray={`${dash} ${circumference - dash}`}
            strokeDashoffset={-offset}
            strokeLinecap="butt"
          />
        );
        offset += dash;
        return segment;
      })}
      <text
        x="60"
        y="60"
        transform="rotate(90 60 60)"
        textAnchor="middle"
        dominantBaseline="central"
        className="fill-zinc-100 font-mono text-lg font-semibold"
      >
        {total}
      </text>
    </svg>
  );
}

export function SpendCharts({ summary }: SpendChartsProps) {
  const byTier = summary?.by_tier ?? {};
  const byProvider = summary?.by_provider ?? {};
  const requestsByTier = summary?.requests_by_tier ?? {};

  const maxTierSpend = Math.max(
    ...TIER_ORDER.map((tier) => byTier[tier] ?? 0),
    0.000001,
  );
  const totalSpend = summary?.total_cost_usd ?? 0;

  const providerEntries = Object.entries(byProvider).sort((a, b) => b[1] - a[1]);
  const maxProviderSpend = Math.max(...providerEntries.map(([, v]) => v), 0.000001);
  const totalRequests = TIER_ORDER.reduce((acc, tier) => acc + (requestsByTier[tier] ?? 0), 0);

  return (
    <section className="grid gap-6 lg:grid-cols-2">
      <div className="forge-card p-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Spend &amp; Traffic by Tier</h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Cost allocation and request share across small, mid, and large tiers
            </p>
          </div>
          <PieChart className="h-4 w-4 text-zinc-500" />
        </div>

        <div className="mt-5 flex flex-col items-center gap-6 sm:flex-row">
          <TierDonutSvg requestsByTier={requestsByTier} />

          <div className="w-full flex-1 space-y-4">
            {TIER_ORDER.map((tier) => {
              const spend = byTier[tier] ?? 0;
              const reqs = requestsByTier[tier] ?? 0;
              const widthPct = totalSpend > 0 ? Math.max((spend / maxTierSpend) * 100, spend > 0 ? 4 : 0) : 0;
              const reqPct = totalRequests > 0 ? (reqs / totalRequests) * 100 : 0;
              const style = TIER_COLORS[tier];

              return (
                <div key={tier} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="flex items-center gap-2 font-medium text-zinc-200">
                      <span className={`h-2 w-2 rounded-full ${style.dot}`} />
                      {style.label}
                    </span>
                    <span className="font-mono text-zinc-400">
                      {formatUsd(spend)} · {formatNumber(reqs)} req ({reqPct.toFixed(0)}%)
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-surface-800">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${style.bar}`}
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Spend by Provider</h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Cumulative USD spend broken down by upstream provider adapter
            </p>
          </div>
          <BarChart3 className="h-4 w-4 text-zinc-500" />
        </div>

        {providerEntries.length === 0 ? (
          <div className="mt-8 flex h-32 items-center justify-center rounded-lg border border-dashed border-zinc-800 text-xs text-zinc-500">
            No routed cost entries recorded for this window yet.
          </div>
        ) : (
          <div className="mt-6 space-y-5">
            {providerEntries.map(([provider, spend]) => {
              const widthPct = Math.max((spend / maxProviderSpend) * 100, spend > 0 ? 4 : 0);
              const sharePct = totalSpend > 0 ? (spend / totalSpend) * 100 : 0;
              const barColor = PROVIDER_COLORS[provider] ?? 'bg-accent';

              return (
                <div key={provider} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-200">
                      {providerDisplayName(provider)}
                    </span>
                    <span className="font-mono text-zinc-400">
                      {formatUsd(spend)} ({sharePct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-surface-800">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${barColor}`}
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
