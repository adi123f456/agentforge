import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowUpRight,
  Bot,
  CheckCircle2,
  Coins,
  Database,
  FileText,
  FlaskConical,
  Loader2,
  RefreshCw,
  Scale,
  ServerOff,
  ShieldCheck,
  Workflow,
  type LucideIcon,
} from 'lucide-react';
import { api } from '../lib/api';
import type { HealthResponse } from '../types/api';
import { StatusBanner } from '../components/StatusBanner';

interface CapabilityCard {
  title: string;
  description: string;
  to: string;
  icon: LucideIcon;
  domain: string;
}

const CAPABILITIES: CapabilityCard[] = [
  {
    title: 'Hybrid RAG Documents',
    description: 'Upload PDFs, index with pgvector HNSW + full-text RRF, and answer with inline citations and grounding verification.',
    to: '/documents',
    icon: FileText,
    domain: 'RAG',
  },
  {
    title: 'ReAct Agent Chat',
    description: 'Streaming Thought-Action-Observation agent sessions with tool execution and persistent conversation memory.',
    to: '/chat',
    icon: Bot,
    domain: 'ReAct',
  },
  {
    title: 'Cost & Model Router',
    description: 'Dynamic routing across Groq (small), NVIDIA NIM (mid), and Claude (large) with real-time savings analytics.',
    to: '/cost',
    icon: Coins,
    domain: 'Router',
  },
  {
    title: 'Observability Traces',
    description: 'Inspect nested spans, token accounting, latency percentiles, and error rates with optional Langfuse export.',
    to: '/traces',
    icon: Activity,
    domain: 'Observability',
  },
  {
    title: 'Human-in-the-Loop Approvals',
    description: 'Review paused high-impact tool calls — approve, reject, or edit arguments before resuming execution.',
    to: '/approvals',
    icon: ShieldCheck,
    domain: 'Memory + HITL',
  },
  {
    title: 'Automated Evals',
    description: 'Run rubric-scored datasets across model tiers and track correctness, groundedness, and relevance trends.',
    to: '/evals',
    icon: FlaskConical,
    domain: 'Evals',
  },
  {
    title: 'Multi-Agent Debate',
    description: 'Structured proponent vs. opponent argumentation culminating in a judge verdict with confidence scoring.',
    to: '/debate',
    icon: Scale,
    domain: 'Debate',
  },
  {
    title: 'Automations & Leads',
    description: 'Webhook-driven multi-step workflows with idempotency keys, retries, and AI lead qualification scoring.',
    to: '/automations',
    icon: Workflow,
    domain: 'Automation',
  },
];

export function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<unknown>(null);

  const loadHealth = useCallback(async (signal?: AbortSignal) => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await api.health(signal);
      setHealth(data);
    } catch (err: unknown) {
      if (signal?.aborted) return;
      setHealthError(err);
    } finally {
      if (!signal?.aborted) {
        setHealthLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadHealth(controller.signal);
    return () => controller.abort();
  }, [loadHealth]);

  const configuredCount = health
    ? Object.values(health.configured_providers).filter(Boolean).length
    : 0;
  const totalProviders = health
    ? Object.keys(health.configured_providers).length
    : 3;

  return (
    <div className="space-y-8">
      <section className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-6 md:flex-row md:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-50 md:text-3xl">
            AgentForge Control Plane
          </h1>
          <p className="mt-2 max-w-2xl text-sm text-zinc-400">
            Unified workspace for grounded RAG, ReAct tool agents, tiered cost routing,
            observability tracing, human approvals, automated evals, debate, and idempotent workflows.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {health ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              API Online ({health.version})
            </span>
          ) : healthLoading ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-zinc-700 bg-surface-900 px-3 py-1 text-xs font-medium text-zinc-300">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
              Checking API...
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
              <ServerOff className="h-3.5 w-3.5" />
              API Offline
            </span>
          )}
          <button
            type="button"
            onClick={() => void loadHealth()}
            disabled={healthLoading}
            className="forge-btn-ghost px-2.5 py-1 text-xs"
            aria-label="Refresh API status"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </section>

      {healthError !== null && (
        <StatusBanner error={healthError} onRetry={() => void loadHealth()} />
      )}

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="forge-card p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
            <span>Database Backend</span>
            <Database className="h-4 w-4 text-zinc-400" />
          </div>
          {healthLoading && !health ? (
            <div className="mt-3 h-7 w-24 animate-pulse rounded bg-zinc-800/80" />
          ) : (
            <p className="mt-3 font-mono text-xl font-semibold text-zinc-100">
              {health ? health.database_backend : '—'}
            </p>
          )}
          <p className="mt-1 text-xs text-zinc-500">
            Dual-mode Supabase pgvector or local in-memory store
          </p>
        </div>

        <div className="forge-card p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
            <span>Configured Providers</span>
            <Coins className="h-4 w-4 text-zinc-400" />
          </div>
          {healthLoading && !health ? (
            <div className="mt-3 h-7 w-20 animate-pulse rounded bg-zinc-800/80" />
          ) : (
            <p className="mt-3 font-mono text-xl font-semibold text-zinc-100">
              {health ? `${configuredCount} / ${totalProviders}` : '—'}
            </p>
          )}
          <p className="mt-1 text-xs text-zinc-500">
            Groq (small) · NVIDIA NIM (mid) · Claude (large)
          </p>
        </div>

        <div className="forge-card p-5 sm:col-span-2 lg:col-span-1">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-zinc-500">
            <span>Environment</span>
            <Activity className="h-4 w-4 text-zinc-400" />
          </div>
          {healthLoading && !health ? (
            <div className="mt-3 h-7 w-28 animate-pulse rounded bg-zinc-800/80" />
          ) : (
            <p className="mt-3 font-mono text-xl font-semibold text-zinc-100">
              {health ? health.environment : '—'}
            </p>
          )}
          <p className="mt-1 text-xs text-zinc-500">
            Secrets strictly sourced from backend <code className="font-mono">.env</code>
          </p>
        </div>
      </section>

      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-semibold text-zinc-100">Platform Capabilities</h2>
          <span className="text-xs text-zinc-500">8 modules mapped to Stage 1 domains</span>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {CAPABILITIES.map(({ title, description, to, icon: Icon, domain }) => (
            <Link
              key={to}
              to={to}
              className="forge-card group flex flex-col justify-between p-5 transition hover:border-accent/50 hover:bg-surface-850"
            >
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/15 text-accent ring-1 ring-accent/25">
                    <Icon className="h-4 w-4" />
                  </div>
                  <ArrowUpRight className="h-4 w-4 text-zinc-600 transition group-hover:text-accent" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-zinc-100">{title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{description}</p>
              </div>
              <div className="mt-4 pt-3 border-t border-zinc-800/70">
                <span className="font-mono text-[11px] text-zinc-500">{domain}</span>
              </div>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
