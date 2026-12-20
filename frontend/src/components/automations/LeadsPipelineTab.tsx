/**
 * Leads Pipeline tab displaying captured leads, AI qualification scores,
 * hot/warm/cold tier badges, research summaries, and one-click lead scoring.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Building2,
  Flame,
  Plus,
  RefreshCw,
  Snowflake,
  Sparkles,
  Sun,
  UserPlus,
  X,
} from 'lucide-react';
import { api } from '../../lib/api';
import type { LeadRecord, LeadScoreResult, PaginatedResponse } from '../../types/api';

const STATUS_FILTERS: Array<LeadRecord['status'] | 'all'> = [
  'all',
  'new',
  'qualified',
  'contacted',
  'converted',
  'disqualified',
];

function TierBadge({ tier }: { tier?: LeadRecord['tier'] }) {
  if (!tier) {
    return (
      <span className="inline-flex items-center rounded-full border border-zinc-800 bg-surface-850 px-2 py-0.5 font-mono text-[11px] text-zinc-500">
        unscored
      </span>
    );
  }
  if (tier === 'hot') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 font-mono text-[11px] font-medium text-rose-300">
        <Flame className="h-3 w-3" />
        hot
      </span>
    );
  }
  if (tier === 'warm') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 font-mono text-[11px] font-medium text-amber-300">
        <Sun className="h-3 w-3" />
        warm
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 font-mono text-[11px] font-medium text-sky-300">
      <Snowflake className="h-3 w-3" />
      cold
    </span>
  );
}

interface LeadsPipelineTabProps {
  refreshSignal: number;
}

export function LeadsPipelineTab({ refreshSignal }: LeadsPipelineTabProps) {
  const [leads, setLeads] = useState<LeadRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<LeadRecord['status'] | 'all'>('all');
  const [scoringId, setScoringId] = useState<string | null>(null);
  const [showAddForm, setShowAddForm] = useState(false);

  const [newName, setNewName] = useState('');
  const [newEmail, setNewEmail] = useState('');
  const [newCompany, setNewCompany] = useState('');
  const [newRole, setNewRole] = useState('');
  const [newSource, setNewSource] = useState('demo');
  const [newNotes, setNewNotes] = useState('');
  const [creating, setCreating] = useState(false);

  const fetchLeads = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const query = statusFilter === 'all' ? '' : `&status=${encodeURIComponent(statusFilter)}`;
      const res = await api.get<PaginatedResponse<LeadRecord>>(
        `/api/leads?limit=100&offset=0${query}`,
      );
      setLeads(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load leads.');
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    void fetchLeads();
  }, [fetchLeads, refreshSignal]);

  const stats = useMemo(() => {
    const scored = leads.filter((l) => typeof l.score === 'number');
    const avg =
      scored.length > 0
        ? scored.reduce((acc, l) => acc + (l.score ?? 0), 0) / scored.length
        : 0;
    return {
      total: leads.length,
      hot: leads.filter((l) => l.tier === 'hot').length,
      warm: leads.filter((l) => l.tier === 'warm').length,
      cold: leads.filter((l) => l.tier === 'cold').length,
      avgScore: Math.round(avg * 10) / 10,
    };
  }, [leads]);

  const handleScoreLead = async (leadId: string) => {
    setScoringId(leadId);
    setError(null);
    try {
      await api.post<LeadScoreResult>(`/api/leads/${leadId}/score`);
      await fetchLeads();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to score lead.');
    } finally {
      setScoringId(null);
    }
  };

  const handleCreateLead = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || !newEmail.trim()) {
      setError('Lead name and email are required.');
      return;
    }
    setCreating(true);
    setError(null);
    try {
      await api.post<LeadRecord>('/api/leads', {
        name: newName.trim(),
        email: newEmail.trim(),
        company: newCompany.trim(),
        role: newRole.trim(),
        source: newSource,
        notes: newNotes.trim(),
      });
      setNewName('');
      setNewEmail('');
      setNewCompany('');
      setNewRole('');
      setNewNotes('');
      setShowAddForm(false);
      await fetchLeads();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create lead.');
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="forge-card p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Total Leads
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold text-zinc-50">{stats.total}</p>
        </div>
        <div className="forge-card p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-rose-400/80">Hot</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-rose-300">{stats.hot}</p>
        </div>
        <div className="forge-card p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-amber-400/80">Warm</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-amber-300">{stats.warm}</p>
        </div>
        <div className="forge-card p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-sky-400/80">Cold</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-sky-300">{stats.cold}</p>
        </div>
        <div className="forge-card p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Avg Score
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold text-accent-hover">
            {stats.avgScore}
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {STATUS_FILTERS.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setStatusFilter(s)}
              className={`rounded-full border px-3 py-1 text-xs font-medium capitalize transition ${
                statusFilter === s
                  ? 'border-accent bg-accent/15 text-zinc-100'
                  : 'border-zinc-800 bg-surface-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
              }`}
            >
              {s}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setShowAddForm((prev) => !prev)}
          className="forge-btn-primary text-xs"
        >
          <Plus className="h-3.5 w-3.5" />
          Add Lead
        </button>
      </div>

      {showAddForm && (
        <form onSubmit={handleCreateLead} className="forge-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <UserPlus className="h-4 w-4 text-accent" />
              Capture Inbound Lead
            </h3>
            <button
              type="button"
              onClick={() => setShowAddForm(false)}
              className="text-zinc-500 hover:text-zinc-200"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <input
              type="text"
              placeholder="Full name *"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              className="forge-input text-xs"
            />
            <input
              type="email"
              placeholder="Work email *"
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
              className="forge-input text-xs"
            />
            <input
              type="text"
              placeholder="Company"
              value={newCompany}
              onChange={(e) => setNewCompany(e.target.value)}
              className="forge-input text-xs"
            />
            <input
              type="text"
              placeholder="Role / Title (e.g. VP Engineering)"
              value={newRole}
              onChange={(e) => setNewRole(e.target.value)}
              className="forge-input text-xs"
            />
            <select
              value={newSource}
              onChange={(e) => setNewSource(e.target.value)}
              className="forge-input text-xs"
            >
              <option value="demo">Source: Demo Request</option>
              <option value="form">Source: Inbound Form</option>
              <option value="referral">Source: Referral</option>
              <option value="enterprise">Source: Enterprise</option>
              <option value="manual">Source: Manual</option>
            </select>
            <input
              type="text"
              placeholder="Notes (budget, timeline, pilot scope...)"
              value={newNotes}
              onChange={(e) => setNewNotes(e.target.value)}
              className="forge-input text-xs"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowAddForm(false)}
              className="forge-btn-ghost text-xs"
            >
              Cancel
            </button>
            <button type="submit" disabled={creating} className="forge-btn-primary text-xs">
              {creating ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : 'Save Lead'}
            </button>
          </div>
        </form>
      )}

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center py-14 text-sm text-zinc-400">
          <RefreshCw className="mr-2 h-4 w-4 animate-spin" />
          Loading leads pipeline...
        </div>
      ) : leads.length === 0 ? (
        <div className="forge-card py-14 text-center">
          <Building2 className="mx-auto h-8 w-8 text-zinc-600" />
          <p className="mt-3 text-sm font-medium text-zinc-200">No leads in pipeline yet</p>
          <p className="mt-1 text-xs text-zinc-500">
            Run the &ldquo;Lead Research &amp; HITL Outreach&rdquo; workflow or add a lead above.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {leads.map((lead) => {
            const summary =
              typeof lead.metadata?.summary === 'string' ? lead.metadata.summary : null;
            const recommended =
              typeof lead.metadata?.recommended_action === 'string'
                ? lead.metadata.recommended_action
                : null;
            const scorePct = typeof lead.score === 'number' ? Math.max(0, Math.min(100, lead.score)) : 0;

            return (
              <div key={lead.id} className="forge-card p-5 space-y-3">
                <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-semibold text-zinc-100">{lead.name}</h3>
                      <TierBadge tier={lead.tier} />
                      <span className="forge-badge font-mono text-[10px] capitalize">
                        {lead.status}
                      </span>
                    </div>
                    <p className="text-xs text-zinc-400">
                      {lead.role ? `${lead.role} · ` : ''}
                      <span className="text-zinc-200">{lead.company || 'Unknown company'}</span> ·{' '}
                      <span className="font-mono text-zinc-400">{lead.email}</span>
                    </p>
                  </div>

                  <div className="flex items-center gap-3 shrink-0">
                    <div className="text-right">
                      <p className="font-mono text-lg font-semibold text-zinc-100">
                        {typeof lead.score === 'number' ? lead.score.toFixed(1) : '—'}
                      </p>
                      <div className="mt-1 h-1.5 w-24 overflow-hidden rounded-full bg-surface-800">
                        <div
                          className={`h-full rounded-full transition-all ${
                            lead.tier === 'hot'
                              ? 'bg-rose-500'
                              : lead.tier === 'warm'
                                ? 'bg-amber-500'
                                : lead.tier === 'cold'
                                  ? 'bg-sky-500'
                                  : 'bg-zinc-600'
                          }`}
                          style={{ width: `${scorePct}%` }}
                        />
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={scoringId === lead.id}
                      onClick={() => void handleScoreLead(lead.id)}
                      className="forge-btn-ghost text-xs"
                    >
                      {scoringId === lead.id ? (
                        <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="h-3.5 w-3.5 text-accent" />
                      )}
                      {typeof lead.score === 'number' ? 'Re-score' : 'Score Lead'}
                    </button>
                  </div>
                </div>

                {summary && (
                  <p className="rounded-lg border border-zinc-800/80 bg-surface-950/70 px-3 py-2 text-xs leading-relaxed text-zinc-300">
                    {summary}
                  </p>
                )}

                {lead.score_reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {lead.score_reasons.map((reason, idx) => (
                      <span
                        key={idx}
                        className="rounded-md border border-zinc-800 bg-surface-850 px-2 py-0.5 text-[11px] text-zinc-400"
                      >
                        {reason}
                      </span>
                    ))}
                  </div>
                )}

                {recommended && (
                  <p className="text-[11px] text-zinc-500">
                    <span className="font-medium text-zinc-400">Next action:</span> {recommended}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
