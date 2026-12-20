/**
 * Slide-over detail drawer inspecting a single evaluation case result,
 * including score breakdown, judge rationale, reference context, and optional
 * Generate -> Critique -> Revise diff artifacts.
 */

import { CheckCircle2, Sparkles, X, XCircle } from 'lucide-react';
import type { EvalCaseResult } from '../../types/api';

export interface CaseRefinementDetail {
  difficulty?: string;
  tags?: string[];
  completeness?: number;
  scoring_mode?: string;
  refiner_applied?: boolean;
  initial_draft?: string;
  critique_points?: string[];
  revised_answer?: string;
  initial_overall?: number;
  score_delta?: number;
  context?: string | null;
}

interface CaseResultDrawerProps {
  result: EvalCaseResult | null;
  detail?: CaseRefinementDetail;
  onClose: () => void;
}

function MetricBar({ label, value, colorClass }: { label: string; value: number; colorClass: string }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-zinc-400">{label}</span>
        <span className="font-mono font-medium text-zinc-100">{pct}%</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-800">
        <div
          className={`h-full rounded-full transition-all ${colorClass}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function CaseResultDrawer({ result, detail, onClose }: CaseResultDrawerProps) {
  if (!result) return null;

  const delta = typeof detail?.score_delta === 'number' ? detail.score_delta : null;
  const completeness = typeof detail?.completeness === 'number' ? detail.completeness : null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="fixed inset-0 bg-black/65 backdrop-blur-sm"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        className="relative z-10 flex h-full w-full max-w-xl flex-col border-l border-zinc-800 bg-surface-900 shadow-2xl"
        role="dialog"
        aria-label={`Case ${result.case_id} evaluation details`}
      >
        <div className="flex items-start justify-between border-b border-zinc-800 px-6 py-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-sm font-semibold text-zinc-100">{result.case_id}</span>
              {result.passed ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" /> Passed
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-300">
                  <XCircle className="h-3 w-3" /> Failed
                </span>
              )}
              {detail?.difficulty && (
                <span className="forge-badge capitalize text-[11px]">{detail.difficulty}</span>
              )}
              {detail?.scoring_mode && (
                <span className="forge-badge font-mono text-[10px]">{detail.scoring_mode}</span>
              )}
            </div>
            <p className="text-xs text-zinc-500">Latency: {result.latency_ms.toFixed(1)} ms</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-surface-800 hover:text-zinc-100"
            aria-label="Close drawer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto px-6 py-5">
          <section className="space-y-3 rounded-lg border border-zinc-800/80 bg-surface-950/60 p-4">
            <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
              Score Breakdown
            </h3>
            <div className="grid gap-3 sm:grid-cols-2">
              <MetricBar label="Overall" value={result.scores.overall} colorClass="bg-accent" />
              <MetricBar
                label="Correctness"
                value={result.scores.correctness}
                colorClass="bg-emerald-400"
              />
              <MetricBar
                label="Groundedness"
                value={result.scores.groundedness}
                colorClass="bg-amber-400"
              />
              <MetricBar
                label="Relevance"
                value={result.scores.relevance}
                colorClass="bg-sky-400"
              />
              {completeness !== null && (
                <MetricBar
                  label="Completeness"
                  value={completeness}
                  colorClass="bg-violet-400"
                />
              )}
            </div>
          </section>

          <section className="space-y-2">
            <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">Prompt</h3>
            <p className="rounded-lg border border-zinc-800 bg-surface-950 p-3 text-sm text-zinc-100">
              {result.input}
            </p>
          </section>

          <section className="space-y-2">
            <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
              Actual Output
            </h3>
            <p className="rounded-lg border border-zinc-800 bg-surface-950 p-3 text-sm leading-relaxed text-zinc-200">
              {result.actual_output}
            </p>
          </section>

          <section className="space-y-2">
            <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
              Expected Output
            </h3>
            <p className="rounded-lg border border-zinc-800/70 bg-surface-950/60 p-3 text-sm leading-relaxed text-zinc-300">
              {result.expected_output}
            </p>
          </section>

          {detail?.context && (
            <section className="space-y-2">
              <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
                Reference Context
              </h3>
              <p className="rounded-lg border border-zinc-800/70 bg-surface-950/40 p-3 font-mono text-xs leading-relaxed text-zinc-400">
                {detail.context}
              </p>
            </section>
          )}

          <section className="space-y-2">
            <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
              Judge Rationale
            </h3>
            <p className="rounded-lg border border-zinc-800 bg-surface-950 p-3 text-xs leading-relaxed text-zinc-300">
              {result.rationale || 'No rationale recorded.'}
            </p>
          </section>

          {detail?.refiner_applied && (
            <section className="space-y-3 rounded-lg border border-indigo-500/30 bg-indigo-500/5 p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  Generate → Critique → Revise Loop
                </span>
                {delta !== null && (
                  <span
                    className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-medium ${
                      delta >= 0
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-rose-500/15 text-rose-300'
                    }`}
                  >
                    Δ {delta >= 0 ? '+' : ''}
                    {(delta * 100).toFixed(1)}%
                  </span>
                )}
              </div>

              {detail.initial_draft && (
                <div>
                  <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    Initial Draft
                    {typeof detail.initial_overall === 'number' && (
                      <span className="ml-2 font-mono text-zinc-400">
                        ({(detail.initial_overall * 100).toFixed(1)}%)
                      </span>
                    )}
                  </p>
                  <p className="mt-1 rounded border border-zinc-800/80 bg-surface-950/70 p-2.5 text-xs text-zinc-300">
                    {detail.initial_draft}
                  </p>
                </div>
              )}

              {detail.critique_points && detail.critique_points.length > 0 && (
                <div>
                  <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    Critique Points
                  </p>
                  <ul className="mt-1 space-y-1 text-xs text-amber-200/90">
                    {detail.critique_points.map((pt, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="text-amber-400">•</span>
                        <span>{pt}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </section>
          )}
        </div>
      </aside>
    </div>
  );
}
