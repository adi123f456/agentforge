/**
 * Router & Cost Analytics Dashboard page (`/cost`).
 * Surfaces KPI spend/savings cards, tier/provider breakdown charts, interactive
 * prompt routing tester, live provider health cards, and paginated cost logs.
 */

import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '../lib/api';
import type { CostEntry, PaginatedResponse } from '../types/api';
import { CostKpiCards } from '../components/cost/CostKpiCards';
import { CostLogTable } from '../components/cost/CostLogTable';
import { PromptRouterTester } from '../components/cost/PromptRouterTester';
import { ProviderHealthCards } from '../components/cost/ProviderHealthCards';
import { SpendCharts } from '../components/cost/SpendCharts';
import type {
  DetailedCostSummary,
  DetailedProviderHealth,
} from '../components/cost/types';

const PAGE_SIZE = 15;
const WINDOW_OPTIONS = [7, 30, 90, 365] as const;

export function CostPage() {
  const [days, setDays] = useState<number>(30);
  const [offset, setOffset] = useState<number>(0);

  const [summary, setSummary] = useState<DetailedCostSummary | null>(null);
  const [costs, setCosts] = useState<PaginatedResponse<CostEntry>>({
    items: [],
    total: 0,
    limit: PAGE_SIZE,
    offset: 0,
  });
  const [providers, setProviders] = useState<DetailedProviderHealth[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const [summaryData, costData, healthData] = await Promise.all([
        api.get<DetailedCostSummary>(`/api/router/costs/summary?days=${days}`, signal),
        api.get<PaginatedResponse<CostEntry>>(
          `/api/router/costs?limit=${PAGE_SIZE}&offset=${offset}&days=${days}`,
          signal,
        ),
        api.get<DetailedProviderHealth[]>('/api/router/providers/health', signal),
      ]);
      setSummary(summaryData);
      setCosts(costData);
      setProviders(healthData);
    } catch (err: unknown) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to load cost analytics.');
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, [days, offset]);

  useEffect(() => {
    const controller = new AbortController();
    void loadDashboard(controller.signal);
    return () => controller.abort();
  }, [loadDashboard]);

  const handleDaysChange = (nextDays: number) => {
    setDays(nextDays);
    setOffset(0);
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 md:flex-row md:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
            Router &amp; Cost Dashboard
          </h1>
          <p className="mt-1.5 text-sm text-zinc-400">
            Tiered model routing across Groq, NVIDIA NIM, and Claude with live baseline savings and provider health.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-zinc-800 bg-surface-900 p-0.5">
            {WINDOW_OPTIONS.map((windowDays) => (
              <button
                key={windowDays}
                type="button"
                onClick={() => handleDaysChange(windowDays)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  days === windowDays
                    ? 'bg-accent text-white'
                    : 'text-zinc-400 hover:text-zinc-100'
                }`}
              >
                {windowDays}d
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void loadDashboard()}
            disabled={loading}
            className="forge-btn-ghost text-xs disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </header>

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
          {error}
        </div>
      )}

      <CostKpiCards summary={summary} loading={loading} days={days} />

      <SpendCharts summary={summary} />

      <PromptRouterTester />

      <ProviderHealthCards providers={providers} loading={loading} />

      <CostLogTable
        items={costs.items}
        total={costs.total}
        limit={costs.limit}
        offset={costs.offset}
        loading={loading}
        onPageChange={setOffset}
      />
    </div>
  );
}

export default CostPage;
