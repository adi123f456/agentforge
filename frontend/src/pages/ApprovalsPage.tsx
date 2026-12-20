/**
 * Human-in-the-Loop (HITL) Approvals Inbox & Memory Explorer page (`/approvals`).
 *
 * Provides status filter tabs (`pending`, `approved`, `rejected`, `edited`, `all`),
 * risk level badges, JSON tool argument inspection, inline Approve / Reject /
 * Edit Args controls with reviewer notes, paused execution state previews, and
 * a compact Memory Explorer tab for managing vector long-term memories.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Brain,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
  Search,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../lib/api';
import { ApprovalCard } from '../components/approvals/ApprovalCard';
import { MemoryExplorer } from '../components/approvals/MemoryExplorer';
import type {
  ApprovalActionRequest,
  ApprovalRecord,
  ApprovalStatus,
  PaginatedResponse,
} from '../types/api';

type StatusTab = ApprovalStatus | 'all';
type MainView = 'approvals' | 'memory';

const STATUS_TABS: { key: StatusTab; label: string }[] = [
  { key: 'pending', label: 'Pending' },
  { key: 'approved', label: 'Approved' },
  { key: 'rejected', label: 'Rejected' },
  { key: 'edited', label: 'Edited' },
  { key: 'all', label: 'All' },
];

export function ApprovalsPage() {
  const [view, setView] = useState<MainView>('approvals');
  const [statusTab, setStatusTab] = useState<StatusTab>('pending');
  const [approvals, setApprovals] = useState<ApprovalRecord[]>([]);
  const [allCounts, setAllCounts] = useState<Record<ApprovalStatus, number>>({
    pending: 0,
    approved: 0,
    rejected: 0,
    edited: 0,
  });
  const [searchText, setSearchText] = useState('');

  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadApprovals = useCallback(async (tab: StatusTab) => {
    setLoading(true);
    setError(null);
    try {
      const qs = new URLSearchParams({ limit: '100', offset: '0' });
      const res = await api.get<PaginatedResponse<ApprovalRecord>>(`/api/approvals?${qs.toString()}`);
      const counts: Record<ApprovalStatus, number> = {
        pending: 0,
        approved: 0,
        rejected: 0,
        edited: 0,
      };
      for (const item of res.items) {
        counts[item.status] += 1;
      }
      setAllCounts(counts);
      setApprovals(tab === 'all' ? res.items : res.items.filter((item) => item.status === tab));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load HITL approvals.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (view === 'approvals') {
      void loadApprovals(statusTab);
    }
  }, [loadApprovals, statusTab, view]);

  const handleAction = async (approvalId: string, payload: ApprovalActionRequest) => {
    setBusyId(approvalId);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.post<ApprovalRecord>(`/api/approvals/${approvalId}/action`, payload);
      setNotice(
        `Approval for "${updated.tool_name}" resolved as "${updated.status}". Paused state is ready for resume.`,
      );
      await loadApprovals(statusTab);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to submit approval decision.');
    } finally {
      setBusyId(null);
    }
  };

  const filteredApprovals = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return approvals;
    return approvals.filter(
      (item) =>
        item.tool_name.toLowerCase().includes(q) ||
        item.reason.toLowerCase().includes(q) ||
        JSON.stringify(item.tool_args).toLowerCase().includes(q),
    );
  }, [approvals, searchText]);

  const totalResolved = allCounts.approved + allCounts.rejected + allCounts.edited;

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 md:flex-row md:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
            Approvals &amp; Memory
          </h1>
          <p className="mt-1.5 text-sm text-zinc-400">
            Review paused high-impact agent tool calls and manage semantic long-term memory.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-zinc-800 bg-surface-900 p-1">
            <button
              type="button"
              onClick={() => setView('approvals')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                view === 'approvals'
                  ? 'bg-accent text-white'
                  : 'text-zinc-400 hover:text-zinc-100'
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Approvals Inbox
              {allCounts.pending > 0 && (
                <span className="rounded-full bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                  {allCounts.pending}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setView('memory')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                view === 'memory'
                  ? 'bg-accent text-white'
                  : 'text-zinc-400 hover:text-zinc-100'
              }`}
            >
              <Brain className="h-3.5 w-3.5" />
              Memory Explorer
            </button>
          </div>
        </div>
      </section>

      {view === 'memory' ? (
        <MemoryExplorer />
      ) : (
        <div className="space-y-5">
          {/* Quick KPI strip */}
          <section className="grid gap-3 sm:grid-cols-3">
            <div className="forge-card flex items-center justify-between p-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-zinc-500">Pending Review</p>
                <p className="mt-1 font-mono text-2xl font-semibold text-amber-300">
                  {allCounts.pending}
                </p>
              </div>
              <Clock className="h-5 w-5 text-amber-400/70" />
            </div>

            <div className="forge-card flex items-center justify-between p-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-zinc-500">Resolved</p>
                <p className="mt-1 font-mono text-2xl font-semibold text-emerald-300">
                  {totalResolved}
                </p>
              </div>
              <CheckCircle2 className="h-5 w-5 text-emerald-400/70" />
            </div>

            <div className="forge-card flex items-center justify-between p-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-zinc-500">Edited &amp; Resumed</p>
                <p className="mt-1 font-mono text-2xl font-semibold text-indigo-300">
                  {allCounts.edited}
                </p>
              </div>
              <ShieldCheck className="h-5 w-5 text-indigo-400/70" />
            </div>
          </section>

          {/* Status Filter Tabs & Search */}
          <section className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-zinc-800 bg-surface-900 p-1">
              {STATUS_TABS.map(({ key, label }) => {
                const count =
                  key === 'all'
                    ? allCounts.pending + totalResolved
                    : allCounts[key];
                const active = statusTab === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setStatusTab(key)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? 'bg-surface-800 text-zinc-50 ring-1 ring-zinc-700'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    <span>{label}</span>
                    <span className="font-mono text-[11px] text-zinc-500">{count}</span>
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-2">
              <div className="relative flex-1 lg:w-72">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                <input
                  type="text"
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  placeholder="Filter by tool, reason, or arg..."
                  className="forge-input pl-9"
                />
              </div>
              <button
                type="button"
                onClick={() => void loadApprovals(statusTab)}
                className="forge-btn-ghost"
                title="Refresh approvals"
              >
                <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>
          </section>

          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
              {error}
            </div>
          )}

          {notice && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
              {notice}
            </div>
          )}

          {/* Approval Cards List */}
          <section className="space-y-4">
            {loading && approvals.length === 0 ? (
              <div className="forge-card flex items-center justify-center gap-2 py-16 text-sm text-zinc-400">
                <Loader2 className="h-4 w-4 animate-spin text-accent" />
                Loading approval queue...
              </div>
            ) : filteredApprovals.length === 0 ? (
              <div className="forge-card flex flex-col items-center justify-center gap-2 py-16 text-center">
                <ShieldCheck className="h-9 w-9 text-zinc-600" />
                <p className="text-sm font-medium text-zinc-300">
                  No {statusTab === 'all' ? '' : `${statusTab} `}approvals
                </p>
                <p className="max-w-sm text-xs text-zinc-500">
                  When a ReAct agent attempts a high-impact tool call, it pauses here for human review before continuing.
                </p>
              </div>
            ) : (
              filteredApprovals.map((approval) => (
                <ApprovalCard
                  key={approval.id}
                  approval={approval}
                  busy={busyId === approval.id}
                  onAction={handleAction}
                />
              ))
            )}
          </section>
        </div>
      )}
    </div>
  );
}
