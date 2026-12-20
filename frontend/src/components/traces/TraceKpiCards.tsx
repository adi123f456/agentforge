import { Activity, AlertTriangle, Clock, Coins } from 'lucide-react';
import type { TraceSummary } from '../../types/api';

interface TraceKpiCardsProps {
  summary: TraceSummary | null;
  loading: boolean;
}

function formatLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms.toFixed(1)}ms`;
}

function formatCost(usd: number): string {
  if (usd === 0) return '$0.0000';
  if (usd < 0.01) return `$${usd.toFixed(5)}`;
  return `$${usd.toFixed(4)}`;
}

function formatTokens(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}k`;
  return count.toLocaleString();
}

export function TraceKpiCards({ summary, loading }: TraceKpiCardsProps) {
  const errorPct = summary ? summary.error_rate * 100 : 0;
  const errorTone =
    errorPct >= 10
      ? 'text-rose-400'
      : errorPct >= 2
        ? 'text-amber-300'
        : 'text-emerald-400';

  return (
    <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Total Traces</span>
          <Activity className="h-4 w-4 text-accent" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-100">
          {loading || !summary ? '—' : summary.total_traces.toLocaleString()}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          {summary ? `${summary.error_count} failed trace${summary.error_count === 1 ? '' : 's'}` : 'Across active filter window'}
        </p>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Avg / P95 Latency</span>
          <Clock className="h-4 w-4 text-sky-400" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-100">
          {loading || !summary ? '—' : formatLatency(summary.avg_latency_ms)}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          P95:{' '}
          <span className="font-mono text-zinc-300">
            {loading || !summary ? '—' : formatLatency(summary.p95_latency_ms)}
          </span>
        </p>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Error Rate</span>
          <AlertTriangle className={`h-4 w-4 ${summary ? errorTone : 'text-zinc-500'}`} />
        </div>
        <p className={`mt-3 font-mono text-2xl font-semibold ${summary && !loading ? errorTone : 'text-zinc-100'}`}>
          {loading || !summary ? '—' : `${errorPct.toFixed(1)}%`}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          {summary && summary.error_count === 0
            ? 'All filtered traces healthy'
            : 'Share of traces with status error'}
        </p>
      </div>

      <div className="forge-card p-5">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
          <span>Total Cost / Tokens</span>
          <Coins className="h-4 w-4 text-amber-400" />
        </div>
        <p className="mt-3 font-mono text-2xl font-semibold text-zinc-100">
          {loading || !summary ? '—' : formatCost(summary.total_cost_usd)}
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Tokens:{' '}
          <span className="font-mono text-zinc-300">
            {loading || !summary ? '—' : formatTokens(summary.total_tokens)}
          </span>
        </p>
      </div>
    </section>
  );
}
