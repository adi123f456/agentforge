import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Layers,
  Loader2,
} from 'lucide-react';
import { api } from '../lib/api';
import { EmptyState, StatusBanner } from '../components/StatusBanner';
import type {
  PaginatedResponse,
  TraceRecord,
  TraceSummary,
} from '../types/api';
import { SpanWaterfallDrawer } from '../components/traces/SpanWaterfallDrawer';
import {
  TraceFilters,
  type TraceFilterState,
} from '../components/traces/TraceFilters';
import { TraceKpiCards } from '../components/traces/TraceKpiCards';

interface ObservabilityHealth {
  status: 'ok' | 'degraded';
  uptime_seconds: number;
  database: { backend: string; status: string };
  langfuse: { configured: boolean; status: string; host?: string };
}

const PAGE_SIZE = 25;

const EMPTY_FILTERS: TraceFilterState = {
  search: '',
  session_id: '',
  model_tier: '',
  status: '',
};

function formatLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms.toFixed(1)}ms`;
}

function formatCost(usd: number): string {
  if (usd === 0) return '$0.0000';
  if (usd < 0.01) return `$${usd.toFixed(5)}`;
  return `$${usd.toFixed(4)}`;
}

function buildQueryParams(
  filters: TraceFilterState,
  includePagination: boolean,
  offset: number,
): string {
  const params = new URLSearchParams();
  if (filters.status) params.set('status', filters.status);
  if (filters.model_tier) params.set('model_tier', filters.model_tier);
  if (filters.session_id.trim()) params.set('session_id', filters.session_id.trim());
  if (filters.search.trim()) params.set('search', filters.search.trim());
  if (includePagination) {
    params.set('limit', String(PAGE_SIZE));
    params.set('offset', String(offset));
  }
  const qs = params.toString();
  return qs ? `?${qs}` : '';
}

export function TracesPage() {
  const [filters, setFilters] = useState<TraceFilterState>(EMPTY_FILTERS);
  const [offset, setOffset] = useState(0);
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [summary, setSummary] = useState<TraceSummary | null>(null);
  const [health, setHealth] = useState<ObservabilityHealth | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<TraceRecord | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const loadHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<ObservabilityHealth>('/api/observability/health', signal);
      setHealth(data);
    } catch {
      // Optional probe — leave badge hidden if unavailable.
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadHealth(controller.signal);
    return () => controller.abort();
  }, [loadHealth, reloadKey]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    const traceQuery = buildQueryParams(filters, true, offset);
    const summaryQuery = buildQueryParams(filters, false, 0);

    Promise.all([
      api.get<PaginatedResponse<TraceRecord>>(
        `/api/observability/traces${traceQuery}`,
        controller.signal,
      ),
      api.get<TraceSummary>(
        `/api/observability/summary${summaryQuery}`,
        controller.signal,
      ),
    ])
      .then(([page, kpi]) => {
        setTraces(page.items);
        setTotal(page.total);
        setSummary(kpi);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [filters, offset, reloadKey]);

  const handleFilterChange = (next: TraceFilterState) => {
    setOffset(0);
    setFilters(next);
  };

  const handleReset = () => {
    setOffset(0);
    setFilters(EMPTY_FILTERS);
  };

  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(offset + PAGE_SIZE, total);
  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;

  return (
    <div className="space-y-6">
      <header className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 md:flex-row md:items-end">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-accent">
            <Activity className="h-3.5 w-3.5" />
            Observability
          </div>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-zinc-50">
            Traces &amp; Span Waterfall
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Inspect end-to-end LLM, tool, retrieval, and agent execution traces with redacted metadata.
          </p>
        </div>

        {health && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-zinc-800 bg-surface-900 px-3 py-1 text-xs text-zinc-300">
              DB: <span className="font-mono text-zinc-100">{health.database.backend}</span>
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
                health.langfuse.configured
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-zinc-800 bg-surface-900 text-zinc-400'
              }`}
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              Langfuse: {health.langfuse.status}
            </span>
          </div>
        )}
      </header>

      <TraceKpiCards summary={summary} loading={loading} />

      <TraceFilters
        filters={filters}
        loading={loading}
        onChange={handleFilterChange}
        onReset={handleReset}
        onRefresh={() => setReloadKey((k) => k + 1)}
      />

      {error !== null && (
        <StatusBanner error={error} onRetry={() => setReloadKey((k) => k + 1)} />
      )}

      <section className="forge-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-sm">
            <thead className="border-b border-zinc-800 bg-surface-900 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              <tr>
                <th className="px-4 py-3">Trace</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Tier / Model</th>
                <th className="px-4 py-3 text-right">Spans</th>
                <th className="px-4 py-3 text-right">Latency</th>
                <th className="px-4 py-3 text-right">Tokens</th>
                <th className="px-4 py-3 text-right">Cost</th>
                <th className="px-4 py-3 text-right">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {loading && traces.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-12 text-center text-sm text-zinc-400">
                    <span className="inline-flex items-center gap-2">
                      <Loader2 className="h-4 w-4 animate-spin text-accent" />
                      Loading traces...
                    </span>
                  </td>
                </tr>
              ) : traces.length === 0 ? (
                <tr>
                  <td colSpan={8} className="p-4">
                    <EmptyState
                      icon={Activity}
                      title="No traces found"
                      description="Run an agent, RAG query, or adjust your active filters to see traces here."
                      className="border-0 bg-transparent shadow-none"
                    />
                  </td>
                </tr>
              ) : (
                traces.map((trace) => {
                  const statusClasses =
                    trace.status === 'error'
                      ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
                      : trace.status === 'running'
                        ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                        : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300';

                  return (
                    <tr
                      key={trace.id}
                      onClick={() => setSelectedTrace(trace)}
                      className="cursor-pointer transition hover:bg-surface-850/90"
                    >
                      <td className="px-4 py-3">
                        <div className="max-w-xs">
                          <p className="truncate font-medium text-zinc-100">{trace.name}</p>
                          <p className="mt-0.5 truncate font-mono text-[11px] text-zinc-500">
                            {trace.session_id ? `session:${trace.session_id}` : trace.id}
                          </p>
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium ${statusClasses}`}
                        >
                          {trace.status}
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex flex-col gap-0.5">
                          {trace.model_tier ? (
                            <span className="font-mono text-xs uppercase text-zinc-200">
                              {trace.model_tier}
                            </span>
                          ) : (
                            <span className="text-xs text-zinc-500">—</span>
                          )}
                          <span className="max-w-[160px] truncate font-mono text-[11px] text-zinc-500">
                            {trace.model ?? trace.provider ?? ''}
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <span className="inline-flex items-center gap-1 font-mono text-xs text-zinc-300">
                          <Layers className="h-3.5 w-3.5 text-zinc-500" />
                          {trace.spans?.length ?? 0}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs text-zinc-200">
                        {formatLatency(trace.latency_ms)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs text-zinc-300">
                        {trace.total_tokens.toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs text-zinc-200">
                        {formatCost(trace.cost_usd)}
                      </td>
                      <td className="px-4 py-3 text-right text-xs text-zinc-500">
                        {new Date(trace.created_at).toLocaleString()}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination footer */}
        <div className="flex flex-col gap-2 border-t border-zinc-800/80 bg-surface-900/70 px-4 py-3 text-xs text-zinc-400 sm:flex-row sm:items-center sm:justify-between">
          <span>
            Showing <span className="font-mono text-zinc-200">{pageStart}</span>–
            <span className="font-mono text-zinc-200">{pageEnd}</span> of{' '}
            <span className="font-mono text-zinc-200">{total}</span> traces
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!hasPrev || loading}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
              className="forge-btn-ghost px-2.5 py-1 text-xs disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              disabled={!hasNext || loading}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
              className="forge-btn-ghost px-2.5 py-1 text-xs disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>

      <SpanWaterfallDrawer
        trace={selectedTrace}
        onClose={() => setSelectedTrace(null)}
      />
    </div>
  );
}
