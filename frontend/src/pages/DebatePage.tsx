/**
 * Live Multi-Agent Debate Arena page with topic input, rounds slider (1-5),
 * model tier selectors, side-by-side Pro vs. Con timeline cards, step-through
 * reveal controls, and the impartial Judge Verdict card.
 */

import { useEffect, useState } from 'react';
import {
  ChevronRight,
  FastForward,
  Loader2,
  Play,
  RotateCcw,
  Scale,
} from 'lucide-react';
import { api } from '../lib/api';
import type { DebateResponse, ModelTier } from '../types/api';
import { RoundTimelineCard } from '../components/debate/RoundTimelineCard';
import { VerdictCard } from '../components/debate/VerdictCard';
import { EmptyState, LoadingState, StatusBanner } from '../components/StatusBanner';

const STARTER_TOPICS = [
  'Should production RAG systems default to strict abstention when context confidence is low?',
  'Is tiered small-to-large LLM routing better than standardizing on a single frontier model?',
  'Should autonomous tool-calling agents require human approval for all external writes?',
];

export function DebatePage() {
  const [topic, setTopic] = useState<string>(STARTER_TOPICS[1]);
  const [context, setContext] = useState<string>('');
  const [rounds, setRounds] = useState<number>(2);
  const [debaterTier, setDebaterTier] = useState<ModelTier>('small');
  const [judgeTier, setJudgeTier] = useState<ModelTier>('mid');

  const [debate, setDebate] = useState<DebateResponse | null>(null);
  const [revealedCount, setRevealedCount] = useState<number>(0);
  const [showVerdict, setShowVerdict] = useState<boolean>(false);
  const [autoReveal, setAutoReveal] = useState<boolean>(false);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (!debate || !autoReveal) return;
    if (revealedCount < debate.rounds.length) {
      const timer = window.setTimeout(() => {
        setRevealedCount((c) => Math.min(c + 1, debate.rounds.length));
      }, 650);
      return () => window.clearTimeout(timer);
    }
    if (!showVerdict) {
      const timer = window.setTimeout(() => {
        setShowVerdict(true);
        setAutoReveal(false);
      }, 650);
      return () => window.clearTimeout(timer);
    }
  }, [debate, autoReveal, revealedCount, showVerdict]);

  const handleStartDebate = async () => {
    const trimmed = topic.trim();
    if (!trimmed) {
      setError('Enter a debate topic to begin.');
      return;
    }
    setLoading(true);
    setError(null);
    setDebate(null);
    setRevealedCount(0);
    setShowVerdict(false);
    setAutoReveal(false);

    try {
      const response = await api.post<DebateResponse>('/api/debate/run', {
        topic: trimmed,
        rounds,
        debater_tier: debaterTier,
        judge_tier: judgeTier,
        context: context.trim() || null,
      });
      setDebate(response);
      setRevealedCount(response.rounds.length > 0 ? 1 : 0);
      setAutoReveal(true);
    } catch (err: unknown) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  const handleNextStep = () => {
    if (!debate) return;
    setAutoReveal(false);
    if (revealedCount < debate.rounds.length) {
      setRevealedCount((c) => c + 1);
    } else {
      setShowVerdict(true);
    }
  };

  const handleRevealAll = () => {
    if (!debate) return;
    setAutoReveal(false);
    setRevealedCount(debate.rounds.length);
    setShowVerdict(true);
  };

  const handleReplay = () => {
    if (!debate) return;
    setShowVerdict(false);
    setRevealedCount(debate.rounds.length > 0 ? 1 : 0);
    setAutoReveal(true);
  };

  const visibleRounds = debate ? debate.rounds.slice(0, revealedCount) : [];
  const allRevealed = debate ? revealedCount >= debate.rounds.length && showVerdict : false;

  return (
    <div className="space-y-6">
      <header className="border-b border-zinc-800/80 pb-5">
        <div className="flex items-center gap-2">
          <Scale className="h-5 w-5 text-accent" />
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
            Multi-Agent Debate Arena
          </h1>
        </div>
        <p className="mt-1.5 text-sm text-zinc-400">
          Pit a Proponent advocate against an Opponent critic across 1–5 structured rounds, then
          let an impartial Judge render a confidence-scored verdict.
        </p>
      </header>

      {/* Configuration panel */}
      <section className="forge-card space-y-4 p-5">
        <div className="space-y-1.5">
          <label htmlFor="debate-topic" className="text-xs font-medium text-zinc-400">
            Debate Topic
          </label>
          <input
            id="debate-topic"
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="e.g., Should we use multi-agent debate to verify high-risk outputs?"
            className="forge-input"
            disabled={loading}
          />
          <div className="flex flex-wrap gap-2 pt-1">
            {STARTER_TOPICS.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => setTopic(sample)}
                disabled={loading}
                className="rounded-full border border-zinc-800 bg-surface-950 px-2.5 py-1 text-[11px] text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-200"
              >
                {sample.length > 52 ? `${sample.slice(0, 52)}…` : sample}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1.5">
          <label htmlFor="debate-context" className="text-xs font-medium text-zinc-400">
            Optional Context / Constraints
          </label>
          <textarea
            id="debate-context"
            rows={2}
            value={context}
            onChange={(e) => setContext(e.target.value)}
            placeholder="Latency SLA, compliance rules, team size, or evidence to ground both sides..."
            className="forge-input resize-none"
            disabled={loading}
          />
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 lg:items-end">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="debate-rounds" className="font-medium text-zinc-400">
                Rounds
              </label>
              <span className="font-mono font-semibold text-zinc-200">{rounds}</span>
            </div>
            <input
              id="debate-rounds"
              type="range"
              min={1}
              max={5}
              step={1}
              value={rounds}
              onChange={(e) => setRounds(Number(e.target.value))}
              disabled={loading}
              className="w-full accent-indigo-500"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="debater-tier" className="text-xs font-medium text-zinc-400">
              Debater Tier
            </label>
            <select
              id="debater-tier"
              value={debaterTier}
              onChange={(e) => setDebaterTier(e.target.value as ModelTier)}
              disabled={loading}
              className="forge-input"
            >
              <option value="small">small (Groq)</option>
              <option value="mid">mid (NIM)</option>
              <option value="large">large (Claude)</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="judge-tier" className="text-xs font-medium text-zinc-400">
              Judge Tier
            </label>
            <select
              id="judge-tier"
              value={judgeTier}
              onChange={(e) => setJudgeTier(e.target.value as ModelTier)}
              disabled={loading}
              className="forge-input"
            >
              <option value="small">small (Groq)</option>
              <option value="mid">mid (NIM)</option>
              <option value="large">large (Claude)</option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => void handleStartDebate()}
            disabled={loading}
            className="forge-btn-primary w-full"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Debating...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Start Debate
              </>
            )}
          </button>
        </div>
      </section>

      {error !== null && (
        <StatusBanner error={error} onRetry={() => void handleStartDebate()} />
      )}

      {loading && <LoadingState label="Running Proponent vs. Opponent debate rounds..." />}

      {!debate && !loading && error === null && (
        <EmptyState
          icon={Scale}
          title="Ready to debate"
          description="Configure a topic, number of rounds, and model tiers above, then click Start Debate to generate arguments and a judge verdict."
        />
      )}

      {/* Step-through reveal bar */}
      {debate && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-surface-900/70 px-4 py-2.5">
          <p className="text-xs text-zinc-400">
            Showing{' '}
            <span className="font-mono font-semibold text-zinc-200">
              {revealedCount} / {debate.rounds.length}
            </span>{' '}
            rounds{showVerdict ? ' + Judge Verdict' : ''}
          </p>
          <div className="flex items-center gap-2">
            {!allRevealed && (
              <>
                <button
                  type="button"
                  onClick={handleNextStep}
                  className="forge-btn-ghost text-xs"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={handleRevealAll}
                  className="forge-btn-ghost text-xs"
                >
                  <FastForward className="h-3.5 w-3.5" />
                  Reveal All
                </button>
              </>
            )}
            <button type="button" onClick={handleReplay} className="forge-btn-ghost text-xs">
              <RotateCcw className="h-3.5 w-3.5" />
              Replay
            </button>
          </div>
        </div>
      )}

      {/* Debate timeline */}
      {visibleRounds.length > 0 && (
        <section className="space-y-4">
          {visibleRounds.map((round, idx) => (
            <RoundTimelineCard
              key={round.round_number}
              round={round}
              isLatest={idx === visibleRounds.length - 1 && !showVerdict}
            />
          ))}
        </section>
      )}

      {/* Judge Verdict */}
      {debate && showVerdict && <VerdictCard debate={debate} />}
    </div>
  );
}
