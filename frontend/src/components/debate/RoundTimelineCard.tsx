/**
 * Side-by-side Proponent vs. Opponent debate round card with subtle reveal
 * styling and neutral moderator synthesis.
 */

import { ShieldAlert, ThumbsUp } from 'lucide-react';
import type { DebateRound } from '../../types/api';

interface RoundTimelineCardProps {
  round: DebateRound;
  isLatest: boolean;
}

export function RoundTimelineCard({ round, isLatest }: RoundTimelineCardProps) {
  return (
    <article
      className={`forge-card overflow-hidden transition-all duration-500 ${
        isLatest ? 'ring-1 ring-accent/40' : ''
      }`}
    >
      <div className="flex items-center justify-between border-b border-zinc-800/80 bg-surface-950/60 px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-accent/20 font-mono text-xs font-semibold text-accent">
            {round.round_number}
          </span>
          <h3 className="text-sm font-semibold text-zinc-100">Round {round.round_number}</h3>
        </div>
        <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
          Pro vs Con
        </span>
      </div>

      <div className="grid divide-y divide-zinc-800/70 md:grid-cols-2 md:divide-x md:divide-y-0">
        <div className="space-y-2 p-5">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
            <ThumbsUp className="h-3 w-3" />
            Proponent (Pro)
          </div>
          <p className="text-sm leading-relaxed text-zinc-200">{round.proponent_argument}</p>
        </div>

        <div className="space-y-2 p-5">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 text-[11px] font-medium text-rose-300">
            <ShieldAlert className="h-3 w-3" />
            Opponent (Con)
          </div>
          <p className="text-sm leading-relaxed text-zinc-200">{round.opponent_argument}</p>
        </div>
      </div>

      {round.synthesis_note && (
        <div className="border-t border-zinc-800/80 bg-surface-950/40 px-5 py-3">
          <p className="text-xs text-zinc-400">
            <span className="font-medium text-zinc-300">Synthesis: </span>
            {round.synthesis_note}
          </p>
        </div>
      )}
    </article>
  );
}
