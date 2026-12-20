/**
 * Compact Memory Explorer panel to list, semantically search, add, and forget
 * user-isolated short-term, long-term, and summary memories.
 */

import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  Brain,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../../lib/api';
import type {
  MemoryItem,
  MemoryQueryResponse,
  MemoryType,
  PaginatedResponse,
} from '../../types/api';

const TYPE_STYLES: Record<MemoryType, string> = {
  short: 'border-sky-500/30 bg-sky-500/10 text-sky-300',
  long: 'border-indigo-500/30 bg-indigo-500/15 text-indigo-300',
  summary: 'border-purple-500/30 bg-purple-500/10 text-purple-300',
};

export function MemoryExplorer() {
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [typeFilter, setTypeFilter] = useState<MemoryType | 'all'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [isSearchActive, setIsSearchActive] = useState(false);

  const [newContent, setNewContent] = useState('');
  const [newType, setNewType] = useState<MemoryType>('long');
  const [newImportance, setNewImportance] = useState(0.7);

  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadMemories = useCallback(
    async (filter: MemoryType | 'all') => {
      setLoading(true);
      setError(null);
      try {
        const qs = new URLSearchParams({ limit: '50', offset: '0' });
        if (filter !== 'all') qs.set('memory_type', filter);
        const res = await api.get<PaginatedResponse<MemoryItem>>(`/api/memory/items?${qs.toString()}`);
        setItems(res.items);
        setTotal(res.total);
        setIsSearchActive(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load memories.');
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    void loadMemories(typeFilter);
  }, [loadMemories, typeFilter]);

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = searchQuery.trim();
    if (!trimmed) {
      await loadMemories(typeFilter);
      return;
    }

    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.post<MemoryQueryResponse>('/api/memory/search', {
        query: trimmed,
        memory_type: typeFilter === 'all' ? undefined : typeFilter,
        top_k: 15,
      });
      setItems(res.items);
      setTotal(res.items.length);
      setIsSearchActive(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Semantic memory search failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleAddMemory = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = newContent.trim();
    if (!trimmed) return;

    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      await api.post<MemoryItem>('/api/memory/items', {
        content: trimmed,
        memory_type: newType,
        importance: newImportance,
      });
      setNewContent('');
      setNotice('Memory stored and embedded (384-dim vector).');
      await loadMemories(typeFilter);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save memory.');
    } finally {
      setSaving(false);
    }
  };

  const handleForget = async (memoryId: string) => {
    setDeletingId(memoryId);
    setError(null);
    setNotice(null);
    try {
      await api.delete<void>(`/api/memory/items/${memoryId}`);
      setItems((prev) => prev.filter((item) => item.id !== memoryId));
      setTotal((prev) => Math.max(0, prev - 1));
      setNotice('Memory removed.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete memory.');
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* Add Memory Form */}
      <form onSubmit={(e) => void handleAddMemory(e)} className="forge-card space-y-4 p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Plus className="h-4 w-4 text-accent" />
            <h2 className="text-sm font-semibold text-zinc-100">Add Semantic Memory</h2>
          </div>
          <span className="font-mono text-[11px] text-zinc-500">pgvector · 384-dim</span>
        </div>

        <textarea
          rows={2}
          value={newContent}
          onChange={(e) => setNewContent(e.target.value)}
          placeholder="Store a durable user preference, project decision, or factual note..."
          className="forge-input resize-none"
          disabled={saving}
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={newType}
              onChange={(e) => setNewType(e.target.value as MemoryType)}
              className="forge-input w-auto"
              aria-label="Memory type"
            >
              <option value="long">Long-term</option>
              <option value="short">Short-term</option>
              <option value="summary">Summary</option>
            </select>

            <label className="flex items-center gap-2 text-xs text-zinc-400">
              <span>Importance</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={newImportance}
                onChange={(e) => setNewImportance(Number(e.target.value))}
                className="accent-indigo-500"
              />
              <span className="w-8 font-mono text-zinc-200">{newImportance.toFixed(2)}</span>
            </label>
          </div>

          <button
            type="submit"
            disabled={saving || !newContent.trim()}
            className="forge-btn-primary"
          >
            {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            Remember
          </button>
        </div>
      </form>

      {/* Search & Filter Bar */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <form onSubmit={(e) => void handleSearch(e)} className="flex flex-1 items-center gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Semantic search (cosine similarity + recency boost)..."
              className="forge-input pl-9"
            />
          </div>
          <button type="submit" disabled={loading} className="forge-btn-ghost">
            Search
          </button>
          {isSearchActive && (
            <button
              type="button"
              onClick={() => {
                setSearchQuery('');
                void loadMemories(typeFilter);
              }}
              className="forge-btn-ghost text-zinc-400"
            >
              Clear
            </button>
          )}
        </form>

        <div className="flex items-center gap-2">
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value as MemoryType | 'all')}
            className="forge-input w-auto"
            aria-label="Filter memories by type"
          >
            <option value="all">All types</option>
            <option value="long">Long-term</option>
            <option value="short">Short-term</option>
            <option value="summary">Summary</option>
          </select>

          <button
            type="button"
            onClick={() => void loadMemories(typeFilter)}
            className="forge-btn-ghost"
            title="Refresh memories"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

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

      {/* Results List */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between text-xs text-zinc-500">
          <span>
            {isSearchActive ? `Semantic matches (${total})` : `Stored memories (${total})`}
          </span>
          <span>Strictly scoped to authenticated user</span>
        </div>

        {loading && items.length === 0 ? (
          <div className="forge-card flex items-center justify-center gap-2 py-12 text-sm text-zinc-400">
            <Loader2 className="h-4 w-4 animate-spin text-accent" />
            Loading memories...
          </div>
        ) : items.length === 0 ? (
          <div className="forge-card flex flex-col items-center justify-center gap-2 py-12 text-center">
            <Brain className="h-8 w-8 text-zinc-600" />
            <p className="text-sm font-medium text-zinc-300">No memories found</p>
            <p className="max-w-sm text-xs text-zinc-500">
              {isSearchActive
                ? 'Try a broader semantic query or clear the filter.'
                : 'Add a durable fact above or let conversations auto-summarize when windows overflow.'}
            </p>
          </div>
        ) : (
          items.map((item) => (
            <div
              key={item.id}
              className="forge-card flex flex-col gap-3 p-4 transition hover:border-zinc-700/80 sm:flex-row sm:items-start sm:justify-between"
            >
              <div className="min-w-0 flex-1 space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${TYPE_STYLES[item.memory_type]}`}
                  >
                    {item.memory_type}
                  </span>
                  <span className="font-mono text-[11px] text-zinc-400">
                    imp {item.importance.toFixed(2)}
                  </span>
                  {item.similarity !== null && item.similarity !== undefined && (
                    <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                      score {item.similarity.toFixed(3)}
                    </span>
                  )}
                  <span className="text-[11px] text-zinc-500">
                    {new Date(item.created_at).toLocaleString()}
                  </span>
                </div>
                <p className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-200">
                  {item.content}
                </p>
              </div>

              <button
                type="button"
                disabled={deletingId === item.id}
                onClick={() => void handleForget(item.id)}
                className="inline-flex shrink-0 items-center justify-center gap-1 rounded-lg border border-zinc-800 bg-surface-950 px-2.5 py-1.5 text-xs font-medium text-zinc-400 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-50"
                title="Forget memory"
              >
                {deletingId === item.id ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                Forget
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
