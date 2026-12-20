import { useMemo, useState } from 'react';
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Coins,
  Copy,
  Layers,
  X,
} from 'lucide-react';
import type { SpanRecord, TraceRecord } from '../../types/api';

interface SpanWaterfallDrawerProps {
  trace: TraceRecord | null;
  onClose: () => void;
}

interface OrderedSpan {
  span: SpanRecord;
  depth: number;
  offsetPct: number;
  widthPct: number;
}

const SPAN_BAR_COLORS: Record<string, string> = {
  llm: 'bg-indigo-500',
  tool: 'bg-amber-500',
  retrieval: 'bg-sky-500',
  router: 'bg-violet-500',
  guardrail: 'bg-emerald-500',
  workflow: 'bg-cyan-500',
  agent: 'bg-cyan-500',
};

const SPAN_BADGE_COLORS: Record<string, string> = {
  llm: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-300',
  tool: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
  retrieval: 'border-sky-500/30 bg-sky-500/10 text-sky-300',
  router: 'border-violet-500/30 bg-violet-500/10 text-violet-300',
  guardrail: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  workflow: 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300',
  agent: 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300',
};

function displaySpanType(span: SpanRecord): string {
  const original = span.output_data?.original_span_type;
  return typeof original === 'string' && original ? original : span.span_type;
}

function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms.toFixed(1)}ms`;
}

function formatCost(usd: number): string {
  if (usd === 0) return '$0.0000';
  if (usd < 0.01) return `$${usd.toFixed(6)}`;
  return `$${usd.toFixed(4)}`;
}

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function buildWaterfall(trace: TraceRecord): OrderedSpan[] {
  const spans = trace.spans ?? [];
  if (spans.length === 0) return [];

  const byId = new Map<string, SpanRecord>();
  const children = new Map<string | null, SpanRecord[]>();
  for (const span of spans) {
    byId.set(span.id, span);
  }
  for (const span of spans) {
    const parentKey = span.parent_id && byId.has(span.parent_id) ? span.parent_id : null;
    const list = children.get(parentKey) ?? [];
    list.push(span);
    children.set(parentKey, list);
  }

  for (const list of children.values()) {
    list.sort((a, b) => Date.parse(a.start_time) - Date.parse(b.start_time));
  }

  const startTimes = spans.map((s) => Date.parse(s.start_time)).filter((t) => !Number.isNaN(t));
  const minStart = startTimes.length > 0 ? Math.min(...startTimes) : Date.parse(trace.created_at);
  const endCandidates = spans.map((s) => {
    const start = Date.parse(s.start_time);
    const explicitEnd = s.end_time ? Date.parse(s.end_time) : NaN;
    if (!Number.isNaN(explicitEnd)) return explicitEnd;
    if (!Number.isNaN(start)) return start + s.latency_ms;
    return minStart;
  });
  const totalWindowMs = Math.max(
    trace.latency_ms || 0,
    ...endCandidates.map((e) => e - minStart),
    1,
  );

  const ordered: OrderedSpan[] = [];
  const visit = (parentId: string | null, depth: number) => {
    const list = children.get(parentId) ?? [];
    for (const span of list) {
      const start = Date.parse(span.start_time);
      const offsetMs = !Number.isNaN(start) ? Math.max(0, start - minStart) : 0;
      const offsetPct = Math.min(98, (offsetMs / totalWindowMs) * 100);
      const rawWidthPct = (Math.max(span.latency_ms, 0) / totalWindowMs) * 100;
      const widthPct = Math.min(100 - offsetPct, Math.max(2, rawWidthPct));
      ordered.push({ span, depth, offsetPct, widthPct });
      visit(span.id, depth + 1);
    }
  };
  visit(null, 0);
  return ordered;
}

export function SpanWaterfallDrawer({ trace, onClose }: SpanWaterfallDrawerProps) {
  const [expandedSpans, setExpandedSpans] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState(false);

  const waterfall = useMemo(() => (trace ? buildWaterfall(trace) : []), [trace]);

  if (!trace) return null;

  const toggleSpan = (spanId: string) => {
    setExpandedSpans((prev) => ({ ...prev, [spanId]: !prev[spanId] }));
  };

  const handleCopyId = async () => {
    try {
      await navigator.clipboard.writeText(trace.id);
      setCopiedId(true);
      window.setTimeout(() => setCopiedId(false), 1500);
    } catch {
      // Clipboard unavailable in restricted browser contexts.
    }
  };

  const statusBadge =
    trace.status === 'error'
      ? 'border-rose-500/30 bg-rose-500/10 text-rose-300'
      : trace.status === 'running'
        ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
        : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300';

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm">
      <div
        className="flex h-full w-full max-w-3xl flex-col border-l border-zinc-800 bg-surface-950 shadow-2xl"
        role="dialog"
        aria-modal="true"
        aria-label={`Trace details for ${trace.name}`}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-zinc-800 bg-surface-900/90 px-6 py-4">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="truncate text-lg font-semibold text-zinc-100">{trace.name}</h2>
              <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${statusBadge}`}>
                {trace.status}
              </span>
              {trace.model_tier && (
                <span className="forge-badge font-mono uppercase">{trace.model_tier}</span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
              <button
                type="button"
                onClick={handleCopyId}
                className="inline-flex items-center gap-1 font-mono text-zinc-400 transition hover:text-zinc-200"
                title="Copy trace ID"
              >
                {copiedId ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                {trace.id}
              </button>
              {trace.session_id && (
                <span className="font-mono text-zinc-500">session: {trace.session_id}</span>
              )}
              <span>{new Date(trace.created_at).toLocaleString()}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-zinc-800 bg-surface-850 p-1.5 text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-100"
            aria-label="Close trace drawer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-6 overflow-y-auto p-6">
          {/* Metrics strip */}
          <div className="grid gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-zinc-500">
                <Clock className="h-3.5 w-3.5" />
                Latency
              </div>
              <p className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {formatMs(trace.latency_ms)}
              </p>
            </div>
            <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-zinc-500">
                <Layers className="h-3.5 w-3.5" />
                Tokens
              </div>
              <p className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {trace.total_tokens.toLocaleString()}
              </p>
              <p className="font-mono text-[10px] text-zinc-500">
                {trace.prompt_tokens} in / {trace.completion_tokens} out
              </p>
            </div>
            <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-zinc-500">
                <Coins className="h-3.5 w-3.5" />
                Cost
              </div>
              <p className="mt-1 font-mono text-sm font-semibold text-zinc-100">
                {formatCost(trace.cost_usd)}
              </p>
            </div>
            <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3">
              <div className="text-[11px] uppercase tracking-wider text-zinc-500">Model</div>
              <p className="mt-1 truncate font-mono text-xs font-medium text-zinc-200" title={trace.model ?? ''}>
                {trace.model ?? '—'}
              </p>
              <p className="text-[10px] text-zinc-500">{trace.provider ?? 'unspecified'}</p>
            </div>
          </div>

          {/* Trace input / output summaries */}
          {(trace.input_summary || trace.output_summary) && (
            <div className="grid gap-3 md:grid-cols-2">
              <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3.5">
                <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                  Input Summary
                </h3>
                <p className="mt-1.5 whitespace-pre-wrap break-words text-xs leading-relaxed text-zinc-300">
                  {trace.input_summary || '—'}
                </p>
              </div>
              <div className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3.5">
                <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                  Output Summary
                </h3>
                <p className="mt-1.5 whitespace-pre-wrap break-words text-xs leading-relaxed text-zinc-300">
                  {trace.output_summary || '—'}
                </p>
              </div>
            </div>
          )}

          {/* Error banner if trace metadata contains error */}
          {typeof trace.metadata?.error === 'string' && trace.metadata.error && (
            <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <div className="min-w-0">
                <p className="font-medium text-rose-300">Trace Error</p>
                <p className="mt-1 break-words font-mono text-[11px] text-rose-200/90">
                  {trace.metadata.error}
                </p>
              </div>
            </div>
          )}

          {/* Span waterfall timeline */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-100">
                Span Waterfall ({waterfall.length})
              </h3>
              <span className="font-mono text-[11px] text-zinc-500">
                Total window: {formatMs(trace.latency_ms)}
              </span>
            </div>

            {waterfall.length === 0 ? (
              <div className="rounded-lg border border-dashed border-zinc-800 bg-surface-900/50 p-6 text-center text-xs text-zinc-500">
                No child spans recorded for this trace.
              </div>
            ) : (
              <div className="divide-y divide-zinc-800/80 overflow-hidden rounded-xl border border-zinc-800/80 bg-surface-900">
                {waterfall.map(({ span, depth, offsetPct, widthPct }) => {
                  const typeLabel = displaySpanType(span);
                  const barColor =
                    span.status === 'error'
                      ? 'bg-rose-500'
                      : SPAN_BAR_COLORS[typeLabel] ?? 'bg-zinc-500';
                  const badgeColor =
                    SPAN_BADGE_COLORS[typeLabel] ?? 'border-zinc-700 bg-zinc-800 text-zinc-300';
                  const isOpen = Boolean(expandedSpans[span.id]);
                  const spanTokens = numberOrNull(span.output_data?.total_tokens);
                  const spanCost = numberOrNull(span.output_data?.cost_usd);

                  return (
                    <div key={span.id} className="bg-surface-900/70">
                      <button
                        type="button"
                        onClick={() => toggleSpan(span.id)}
                        className="flex w-full items-center gap-3 px-4 py-3 text-left transition hover:bg-surface-850"
                      >
                        <div
                          className="flex min-w-0 flex-1 items-center gap-2"
                          style={{ paddingLeft: `${Math.min(depth, 5) * 16}px` }}
                        >
                          {isOpen ? (
                            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                          )}
                          <span
                            className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase ${badgeColor}`}
                          >
                            {typeLabel}
                          </span>
                          <span className="truncate text-xs font-medium text-zinc-100">
                            {span.name}
                          </span>
                          {span.status === 'error' && (
                            <span className="shrink-0 rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-300">
                              error
                            </span>
                          )}
                        </div>

                        <div className="hidden w-40 shrink-0 sm:block">
                          <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-surface-950 ring-1 ring-zinc-800">
                            <div
                              className={`absolute top-0 h-full rounded-full ${barColor}`}
                              style={{ left: `${offsetPct}%`, width: `${widthPct}%` }}
                            />
                          </div>
                        </div>

                        <div className="w-24 shrink-0 text-right font-mono text-[11px] text-zinc-300">
                          {formatMs(span.latency_ms)}
                        </div>
                      </button>

                      {isOpen && (
                        <div className="space-y-3 border-t border-zinc-800/70 bg-surface-950/70 px-5 py-4">
                          <div className="flex flex-wrap items-center gap-4 text-[11px] text-zinc-400">
                            <span>
                              Start:{' '}
                              <span className="font-mono text-zinc-300">
                                {new Date(span.start_time).toLocaleTimeString()}
                              </span>
                            </span>
                            <span>
                              Duration:{' '}
                              <span className="font-mono text-zinc-300">
                                {formatMs(span.latency_ms)}
                              </span>
                            </span>
                            {spanTokens !== null && (
                              <span>
                                Tokens:{' '}
                                <span className="font-mono text-zinc-300">{spanTokens}</span>
                              </span>
                            )}
                            {spanCost !== null && (
                              <span>
                                Cost:{' '}
                                <span className="font-mono text-zinc-300">
                                  {formatCost(spanCost)}
                                </span>
                              </span>
                            )}
                          </div>

                          {span.error && (
                            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 font-mono text-[11px] text-rose-200">
                              {span.error}
                            </div>
                          )}

                          <div className="grid gap-3 md:grid-cols-2">
                            <div>
                              <p className="mb-1 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
                                Input Metadata
                              </p>
                              <pre className="max-h-48 overflow-auto rounded-lg border border-zinc-800 bg-surface-900 p-2.5 font-mono text-[11px] text-zinc-300">
                                {JSON.stringify(span.input_data ?? {}, null, 2)}
                              </pre>
                            </div>
                            <div>
                              <p className="mb-1 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
                                Output Metadata
                              </p>
                              <pre className="max-h-48 overflow-auto rounded-lg border border-zinc-800 bg-surface-900 p-2.5 font-mono text-[11px] text-zinc-300">
                                {JSON.stringify(span.output_data ?? {}, null, 2)}
                              </pre>
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Trace metadata */}
          {Object.keys(trace.metadata ?? {}).length > 0 && (
            <section className="space-y-2">
              <h3 className="text-sm font-semibold text-zinc-100">Trace Metadata</h3>
              <pre className="max-h-56 overflow-auto rounded-xl border border-zinc-800/80 bg-surface-900 p-3.5 font-mono text-[11px] text-zinc-300">
                {JSON.stringify(trace.metadata, null, 2)}
              </pre>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
