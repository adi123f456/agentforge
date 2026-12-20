import { RefreshCw, RotateCcw, Search } from 'lucide-react';
import type { ModelTier } from '../../types/api';

export interface TraceFilterState {
  search: string;
  session_id: string;
  model_tier: '' | ModelTier;
  status: '' | 'ok' | 'error' | 'running';
}

interface TraceFiltersProps {
  filters: TraceFilterState;
  loading: boolean;
  onChange: (next: TraceFilterState) => void;
  onReset: () => void;
  onRefresh: () => void;
}

export function TraceFilters({
  filters,
  loading,
  onChange,
  onReset,
  onRefresh,
}: TraceFiltersProps) {
  const hasFilters = Boolean(
    filters.search || filters.session_id || filters.model_tier || filters.status,
  );

  return (
    <section className="forge-card p-4">
      <div className="grid gap-3 md:grid-cols-12">
        <div className="relative md:col-span-4">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
          <input
            type="text"
            value={filters.search}
            onChange={(e) => onChange({ ...filters, search: e.target.value })}
            placeholder="Search trace name, model, summary..."
            className="forge-input pl-9"
            aria-label="Search traces"
          />
        </div>

        <div className="md:col-span-3">
          <input
            type="text"
            value={filters.session_id}
            onChange={(e) => onChange({ ...filters, session_id: e.target.value })}
            placeholder="Session ID filter"
            className="forge-input font-mono text-xs"
            aria-label="Filter by session ID"
          />
        </div>

        <div className="md:col-span-2">
          <select
            value={filters.model_tier}
            onChange={(e) =>
              onChange({ ...filters, model_tier: e.target.value as '' | ModelTier })
            }
            className="forge-input"
            aria-label="Filter by model tier"
          >
            <option value="">All Tiers</option>
            <option value="small">Small (Groq)</option>
            <option value="mid">Mid (NIM)</option>
            <option value="large">Large (Claude)</option>
          </select>
        </div>

        <div className="md:col-span-2">
          <select
            value={filters.status}
            onChange={(e) =>
              onChange({
                ...filters,
                status: e.target.value as '' | 'ok' | 'error' | 'running',
              })
            }
            className="forge-input"
            aria-label="Filter by status"
          >
            <option value="">All Status</option>
            <option value="ok">OK</option>
            <option value="error">Error</option>
            <option value="running">Running</option>
          </select>
        </div>

        <div className="flex items-center justify-end gap-2 md:col-span-1">
          {hasFilters && (
            <button
              type="button"
              onClick={onReset}
              className="forge-btn-ghost px-2.5"
              title="Reset filters"
              aria-label="Reset filters"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
          )}
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="forge-btn-ghost px-2.5"
            title="Refresh traces"
            aria-label="Refresh traces"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>
    </section>
  );
}
