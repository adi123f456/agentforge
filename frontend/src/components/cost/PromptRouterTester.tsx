/**
 * Interactive Prompt Router Tester calling `POST /api/router/route`.
 * Lets users inspect difficulty classification, tier override behavior,
 * estimated USD cost, confidence score, rationale, and fallback chain.
 */

import { useState, type FormEvent } from 'react';
import { ArrowRight, Loader2, Route, Sparkles } from 'lucide-react';
import { api } from '../../lib/api';
import type { ModelTier, RouteDecision } from '../../types/api';
import { formatUsd, providerDisplayName, tierBadgeClasses, tierLabel } from './types';

const EXAMPLE_PROMPTS: { label: string; prompt: string }[] = [
  {
    label: 'Easy',
    prompt: 'What is the capital of Japan and what time zone is it in?',
  },
  {
    label: 'Medium',
    prompt: 'Compare Postgres and Redis for session storage, listing pros and cons for latency, durability, and cost.',
  },
  {
    label: 'Hard',
    prompt:
      'Design a distributed multi-region microservice architecture with Raft consensus, deadlock prevention, and a full threat model. Compare trade-offs step-by-step and return strict JSON schema output.',
  },
];

export function PromptRouterTester() {
  const [prompt, setPrompt] = useState('');
  const [preferredTier, setPreferredTier] = useState<ModelTier | ''>('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [decision, setDecision] = useState<RouteDecision | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const result = await api.post<RouteDecision>('/api/router/route', {
        prompt: trimmed,
        preferred_tier: preferredTier || null,
      });
      setDecision(result);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Routing request failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="forge-card p-5">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Route className="h-4 w-4 text-accent" />
            Prompt Router Tester
          </h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Test deterministic difficulty classification, tier overrides, and fallback chains live
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {EXAMPLE_PROMPTS.map((sample) => (
            <button
              key={sample.label}
              type="button"
              onClick={() => setPrompt(sample.prompt)}
              className="forge-btn-ghost px-2.5 py-1 text-xs"
            >
              <Sparkles className="h-3 w-3 text-accent" />
              {sample.label}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-3">
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          placeholder="Enter a prompt to preview which model tier and fallback chain the router selects..."
          className="forge-input resize-y font-mono text-xs leading-relaxed"
        />

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2">
            <label htmlFor="preferred-tier" className="text-xs text-zinc-400">
              Tier Override:
            </label>
            <select
              id="preferred-tier"
              value={preferredTier}
              onChange={(e) => setPreferredTier(e.target.value as ModelTier | '')}
              className="rounded-lg border border-zinc-800 bg-surface-950 px-2.5 py-1.5 text-xs text-zinc-200 focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent"
            >
              <option value="">Auto (classify prompt)</option>
              <option value="small">small — Groq</option>
              <option value="mid">mid — NVIDIA NIM</option>
              <option value="large">large — Anthropic Claude</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={loading || !prompt.trim()}
            className="forge-btn-primary text-xs"
          >
            {loading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Routing...
              </>
            ) : (
              <>
                <Route className="h-3.5 w-3.5" />
                Route Prompt
              </>
            )}
          </button>
        </div>
      </form>

      {error && (
        <div className="mt-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {decision && (
        <div className="mt-4 space-y-4 rounded-lg border border-zinc-800 bg-surface-950/70 p-4">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="text-[11px] uppercase tracking-wider text-zinc-500">Selected Tier</p>
              <span
                className={`mt-1.5 inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${tierBadgeClasses(
                  decision.selected_tier,
                )}`}
              >
                {tierLabel(decision.selected_tier)}
              </span>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-zinc-500">Difficulty</p>
              <p className="mt-1.5 font-mono text-sm font-semibold capitalize text-zinc-100">
                {decision.difficulty}
              </p>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-zinc-500">Provider / Model</p>
              <p className="mt-1.5 truncate font-mono text-xs text-zinc-200" title={decision.model}>
                {providerDisplayName(decision.provider)} · {decision.model}
              </p>
            </div>

            <div>
              <p className="text-[11px] uppercase tracking-wider text-zinc-500">Est. Cost / Conf.</p>
              <p className="mt-1.5 font-mono text-xs text-zinc-200">
                {formatUsd(decision.estimated_cost_usd)} · {(decision.confidence * 100).toFixed(0)}%
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3">
            <span className="text-[11px] uppercase tracking-wider text-zinc-500">Fallback Chain:</span>
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium ${tierBadgeClasses(
                decision.selected_tier,
              )}`}
            >
              {decision.selected_tier}
            </span>
            {decision.fallback_chain.map((tier) => (
              <span key={tier} className="inline-flex items-center gap-1.5">
                <ArrowRight className="h-3 w-3 text-zinc-600" />
                <span className="forge-badge font-mono text-[11px]">{tier}</span>
              </span>
            ))}
          </div>

          <p className="text-xs leading-relaxed text-zinc-400">{decision.reason}</p>
        </div>
      )}
    </section>
  );
}
