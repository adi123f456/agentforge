/**
 * Judge verdict card displaying winner badge, confidence bar, executive
 * summary, key strengths, unresolved risks, and execution telemetry.
 */

import { AlertCircle, CheckCircle2, Scale, Trophy } from 'lucide-react';
import type { DebateResponse } from '../../types/api';

interface VerdictCardProps {
  debate: DebateResponse;
}

const WINNER_STYLES: Record<
  DebateResponse['verdict']['winner'],
  { label: string; badgeClass: string; barClass: string }
> = {
  proponent: {
    label: 'Winner: Proponent (Pro)',
    badgeClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200',
    barClass: 'bg-emerald-400',
  },
  opponent: {
    label: 'Winner: Opponent (Con)',
    badgeClass: 'border-rose-500/40 bg-rose-500/15 text-rose-200',
    barClass: 'bg-rose-400',
  },
  draw: {
    label: 'Verdict: Draw',
    badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
    barClass: 'bg-amber-400',
  },
};

export function VerdictCard({ debate }: VerdictCardProps) {
  const { verdict } = debate;
  const style = WINNER_STYLES[verdict.winner];
  const confidencePct = Math.round(Math.max(0, Math.min(1, verdict.confidence)) * 100);

  return (
    <section className="forge-card overflow-hidden border-accent/40 bg-surface-900">
      <div className="flex flex-col justify-between gap-3 border-b border-zinc-800/80 bg-accent/10 px-6 py-4 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/20 text-accent ring-1 ring-accent/40">
            <Scale className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-zinc-50">Judge Verdict</h2>
            <p className="text-xs text-zinc-400">Impartial synthesis across all debate rounds</p>
          </div>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${style.badgeClass}`}
        >
          <Trophy className="h-3.5 w-3.5" />
          {style.label}
        </span>
      </div>

      <div className="space-y-5 p-6">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium uppercase tracking-wider text-zinc-500">Confidence</span>
            <span className="font-mono text-sm font-semibold text-zinc-100">{confidencePct}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-surface-800">
            <div
              className={`h-full rounded-full transition-all duration-700 ${style.barClass}`}
              style={{ width: `${confidencePct}%` }}
            />
          </div>
        </div>

        <p className="rounded-lg border border-zinc-800 bg-surface-950/70 p-4 text-sm leading-relaxed text-zinc-200">
          {verdict.summary}
        </p>

        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-4">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Key Takeaways & Strengths
            </h3>
            <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-zinc-300">
              {verdict.key_strengths.map((point, idx) => (
                <li key={idx} className="flex gap-2">
                  <span className="text-emerald-400">•</span>
                  <span>{point}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-4">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-300">
              <AlertCircle className="h-3.5 w-3.5" />
              Unresolved Risks
            </h3>
            <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-zinc-300">
              {verdict.unresolved_risks.map((risk, idx) => (
                <li key={idx} className="flex gap-2">
                  <span className="text-amber-400">•</span>
                  <span>{risk}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 border-t border-zinc-800/70 pt-3 font-mono text-[11px] text-zinc-500">
          <span>Rounds: {debate.rounds.length}</span>
          <span>Tokens: {debate.usage.total_tokens}</span>
          <span>Cost: ${debate.cost_usd.toFixed(6)}</span>
          <span>Latency: {debate.latency_ms.toFixed(0)} ms</span>
        </div>
      </div>
    </section>
  );
}
