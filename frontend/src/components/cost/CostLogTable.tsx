/**
 * Paginated cost log table listing individual routed LLM requests with token
 * counts, USD cost, tier badges, provider metadata, and latency.
 */

import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { CostEntry } from '../../types/api';
import {
  formatNumber,
  formatUsd,
  providerDisplayName,
  tierBadgeClasses,
} from './types';

interface CostLogTableProps {
  items: CostEntry[];
  total: number;
  limit: number;
  offset: number;
  loading: boolean;
  onPageChange: (nextOffset: number) => void;
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function CostLogTable({
  items,
  total,
  limit,
  offset,
  loading,
  onPageChange,
}: CostLogTableProps) {
  const start = total === 0 ? 0 : offset + 1;
  const end = Math.min(total, offset + items.length);
  const canPrev = offset > 0;
  const canNext = offset + limit < total;

  return (
    <section className="forge-card overflow-hidden">
      <div className="flex flex-col justify-between gap-2 border-b border-zinc-800/80 px-5 py-4 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">Request Cost Log</h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Persisted per-request token and USD accounting scoped to your user account
          </p>
        </div>
        <span className="font-mono text-xs text-zinc-400">
          {start}–{end} of {formatNumber(total)}
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-zinc-800/80 bg-surface-950/60 text-[11px] uppercase tracking-wider text-zinc-500">
            <tr>
              <th className="px-5 py-3 font-medium">Timestamp</th>
              <th className="px-4 py-3 font-medium">Tier</th>
              <th className="px-4 py-3 font-medium">Provider / Model</th>
              <th className="px-4 py-3 text-right font-medium">Prompt</th>
              <th className="px-4 py-3 text-right font-medium">Completion</th>
              <th className="px-4 py-3 text-right font-medium">Total</th>
              <th className="px-4 py-3 text-right font-medium">Cost (USD)</th>
              <th className="px-5 py-3 text-right font-medium">Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/60">
            {loading && items.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-5 py-8 text-center text-zinc-500">
                  Loading cost log...
                </td>
              </tr>
            ) : items.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-5 py-10 text-center text-zinc-500">
                  No cost entries found for this timeframe.
                </td>
              </tr>
            ) : (
              items.map((entry) => (
                <tr key={entry.id} className="transition hover:bg-surface-850/70">
                  <td className="whitespace-nowrap px-5 py-3 font-mono text-zinc-400">
                    {formatTimestamp(entry.created_at)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3">
                    <span
                      className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium ${tierBadgeClasses(
                        entry.tier,
                      )}`}
                    >
                      {entry.tier}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <div className="font-medium text-zinc-200">
                      {providerDisplayName(entry.provider)}
                    </div>
                    <div className="font-mono text-[11px] text-zinc-500">{entry.model}</div>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-zinc-300">
                    {formatNumber(entry.prompt_tokens)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-zinc-300">
                    {formatNumber(entry.completion_tokens)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-zinc-100">
                    {formatNumber(entry.total_tokens)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-right font-mono font-medium text-emerald-300">
                    {formatUsd(entry.cost_usd)}
                  </td>
                  <td className="whitespace-nowrap px-5 py-3 text-right font-mono text-zinc-400">
                    {entry.latency_ms.toFixed(0)} ms
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      <div className="flex items-center justify-between border-t border-zinc-800/80 px-5 py-3">
        <span className="text-xs text-zinc-500">
          Page {total === 0 ? 0 : Math.floor(offset / limit) + 1} of{' '}
          {total === 0 ? 0 : Math.ceil(total / limit)}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!canPrev || loading}
            onClick={() => onPageChange(Math.max(0, offset - limit))}
            className="forge-btn-ghost px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            Previous
          </button>
          <button
            type="button"
            disabled={!canNext || loading}
            onClick={() => onPageChange(offset + limit)}
            className="forge-btn-ghost px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-40"
          >
            Next
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </section>
  );
}
