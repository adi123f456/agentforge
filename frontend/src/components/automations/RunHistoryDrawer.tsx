/**
 * Slide-over drawer presenting execution run history, retry counts,
 * idempotency keys, error details, and expandable per-step retry backoff logs.
 */

import { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  KeyRound,
  RefreshCw,
  X,
  XCircle,
} from 'lucide-react';
import { api } from '../../lib/api';
import type {
  AutomationRecord,
  AutomationRunRecord,
  PaginatedResponse,
} from '../../types/api';

interface RunHistoryDrawerProps {
  automation: AutomationRecord | null;
  refreshToken: number;
  onClose: () => void;
}

function statusBadgeClass(status: AutomationRunRecord['status']): string {
  switch (status) {
    case 'succeeded':
      return 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300';
    case 'failed':
      return 'border-rose-500/30 bg-rose-500/10 text-rose-300';
    case 'running':
      return 'border-sky-500/30 bg-sky-500/10 text-sky-300';
    case 'cancelled':
      return 'border-zinc-700 bg-zinc-800 text-zinc-400';
    default:
      return 'border-amber-500/30 bg-amber-500/10 text-amber-300';
  }
}

export function RunHistoryDrawer({
  automation,
  refreshToken,
  onClose,
}: RunHistoryDrawerProps) {
  const [runs, setRuns] = useState<AutomationRunRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);

  useEffect(() => {
    if (!automation) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    api
      .get<PaginatedResponse<AutomationRunRecord>>(
        `/api/automations/${automation.id}/runs?limit=50&offset=0`,
        controller.signal,
      )
      .then((res) => {
        setRuns(res.items);
        if (res.items.length > 0 && !expandedRunId) {
          setExpandedRunId(res.items[0].id);
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : 'Failed to load run history');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [automation, refreshToken]);

  if (!automation) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-zinc-800 bg-surface-900 shadow-2xl">
        <div className="flex items-start justify-between border-b border-zinc-800 px-6 py-4">
          <div>
            <h2 className="text-base font-semibold text-zinc-50">Run History</h2>
            <p className="mt-0.5 text-xs text-zinc-400">{automation.name}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-surface-800 hover:text-zinc-100"
            aria-label="Close run history"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-6 space-y-3">
          {loading && (
            <div className="flex items-center justify-center py-12 text-sm text-zinc-400">
              <RefreshCw className="mr-2 h-4 w-4 animate-spin" />
              Loading execution history...
            </div>
          )}

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {!loading && !error && runs.length === 0 && (
            <div className="rounded-xl border border-dashed border-zinc-800 py-14 text-center">
              <Clock className="mx-auto h-7 w-7 text-zinc-600" />
              <p className="mt-3 text-sm font-medium text-zinc-300">No runs recorded yet</p>
              <p className="mt-1 text-xs text-zinc-500">
                Use &ldquo;Trigger Test Run&rdquo; or send a signed webhook to execute this workflow.
              </p>
            </div>
          )}

          {!loading &&
            runs.map((run) => {
              const isExpanded = expandedRunId === run.id;
              return (
                <div
                  key={run.id}
                  className="rounded-xl border border-zinc-800 bg-surface-950/70 overflow-hidden"
                >
                  <button
                    type="button"
                    onClick={() => setExpandedRunId(isExpanded ? null : run.id)}
                    className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-surface-850/60"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      {isExpanded ? (
                        <ChevronDown className="h-4 w-4 shrink-0 text-zinc-500" />
                      ) : (
                        <ChevronRight className="h-4 w-4 shrink-0 text-zinc-500" />
                      )}
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium ${statusBadgeClass(
                          run.status,
                        )}`}
                      >
                        {run.status === 'succeeded' && <CheckCircle2 className="h-3 w-3" />}
                        {run.status === 'failed' && <XCircle className="h-3 w-3" />}
                        {run.status}
                      </span>
                      <span className="truncate font-mono text-xs text-zinc-300">
                        {run.id.slice(0, 8)}
                      </span>
                    </div>

                    <div className="flex items-center gap-3 shrink-0 text-[11px] text-zinc-400">
                      <span className="inline-flex items-center gap-1 font-mono">
                        <RefreshCw className="h-3 w-3 text-zinc-500" />
                        {run.retry_count} {run.retry_count === 1 ? 'retry' : 'retries'}
                      </span>
                      <span>{new Date(run.created_at).toLocaleString()}</span>
                    </div>
                  </button>

                  {isExpanded && (
                    <div className="border-t border-zinc-800/80 px-4 py-3.5 space-y-3">
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-zinc-400">
                        <span className="inline-flex items-center gap-1 font-mono text-zinc-300">
                          <KeyRound className="h-3 w-3 text-accent" />
                          idempotency_key: {run.idempotency_key}
                        </span>
                      </div>

                      {run.error && (
                        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                          {run.error}
                        </div>
                      )}

                      <div className="space-y-2">
                        <p className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                          Step Executions ({run.step_outputs.length})
                        </p>
                        {run.step_outputs.map((stepOut, idx) => {
                          const stepStatus = String(stepOut.status ?? 'unknown');
                          const retryCount = Number(stepOut.retry_count ?? 0);
                          const stepError = stepOut.error ? String(stepOut.error) : null;
                          const retryHistory = Array.isArray(stepOut.retry_history)
                            ? stepOut.retry_history
                            : [];
                          return (
                            <div
                              key={`${run.id}-${String(stepOut.step_id ?? idx)}`}
                              className="rounded-lg border border-zinc-800/80 bg-surface-900 p-3 space-y-2"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-medium text-zinc-100">
                                  {idx + 1}. {String(stepOut.name ?? stepOut.step_id)}
                                </span>
                                <div className="flex items-center gap-2 font-mono text-[10px]">
                                  <span className="text-zinc-500">
                                    retries: {retryCount}/{String(stepOut.max_retries ?? 0)}
                                  </span>
                                  <span
                                    className={
                                      stepStatus === 'succeeded'
                                        ? 'text-emerald-400'
                                        : stepStatus === 'failed'
                                          ? 'text-rose-400'
                                          : 'text-amber-400'
                                    }
                                  >
                                    {stepStatus}
                                  </span>
                                </div>
                              </div>

                              {stepError && (
                                <p className="text-xs text-rose-300">{stepError}</p>
                              )}

                              {retryHistory.length > 0 && (
                                <div className="rounded bg-surface-950 px-2.5 py-2 font-mono text-[10px] text-amber-300/90 space-y-1">
                                  {retryHistory.map((entry, rIdx) => {
                                    const item = entry as Record<string, unknown>;
                                    return (
                                      <div key={rIdx}>
                                        attempt {String(item.attempt ?? rIdx + 1)}: backoff{' '}
                                        {String(item.backoff_seconds ?? 0)}s —{' '}
                                        {String(item.error ?? '')}
                                      </div>
                                    );
                                  })}
                                </div>
                              )}

                              {stepOut.output != null && (
                                <pre className="max-h-40 overflow-auto rounded bg-surface-950 p-2 font-mono text-[11px] text-zinc-300">
                                  {JSON.stringify(stepOut.output, null, 2)}
                                </pre>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
        </div>
      </div>
    </div>
  );
}
