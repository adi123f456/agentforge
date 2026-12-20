import { useState, type FormEvent } from 'react';
import {
  AlertCircle,
  BookOpen,
  Bot,
  CheckCircle2,
  Loader2,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  User,
} from 'lucide-react';
import { api, ApiClientError } from '../../lib/api';
import type {
  Citation,
  ModelTier,
  RAGQueryRequest,
  RAGQueryResponse,
} from '../../types/api';

interface ChatTurn {
  id: string;
  query: string;
  response?: RAGQueryResponse;
  error?: string;
}

interface RagChatPanelProps {
  selectedDocIds: string[];
  totalDocuments: number;
  onClearFilter: () => void;
  onOpenCitation: (citation: Citation) => void;
}

function hasInjectionWarning(response: RAGQueryResponse): boolean {
  const rationale = response.grounding?.rationale ?? '';
  return (
    response.provider === 'guardrail' ||
    rationale.toLowerCase().includes('security: prompt-injection') ||
    rationale.toLowerCase().includes('injection detected')
  );
}

export function RagChatPanel({
  selectedDocIds,
  totalDocuments,
  onClearFilter,
  onOpenCitation,
}: RagChatPanelProps) {
  const [query, setQuery] = useState('');
  const [tier, setTier] = useState<ModelTier>('small');
  const [topK, setTopK] = useState(5);
  const [verifyGrounding, setVerifyGrounding] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [turns, setTurns] = useState<ChatTurn[]>([]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || submitting) return;

    const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setTurns((prev) => [...prev, { id: turnId, query: trimmed }]);
    setQuery('');
    setSubmitting(true);

    const payload: RAGQueryRequest = {
      query: trimmed,
      document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
      top_k: topK,
      tier,
      verify_grounding: verifyGrounding,
    };

    try {
      const response = await api.post<RAGQueryResponse>('/api/rag/query', payload);
      setTurns((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, response } : turn)),
      );
    } catch (err: unknown) {
      const message =
        err instanceof ApiClientError
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Query failed.';
      setTurns((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, error: message } : turn)),
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="forge-card flex h-[calc(100vh-14rem)] min-h-[540px] flex-col overflow-hidden">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 bg-surface-900 px-5 py-3.5">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/15 text-accent ring-1 ring-accent/30">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Grounded RAG Q&amp;A</h2>
            <p className="text-[11px] text-zinc-500">
              Hybrid pgvector + BM25 RRF retrieval with strict citations
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={tier}
            onChange={(e) => setTier(e.target.value as ModelTier)}
            className="rounded-lg border border-zinc-800 bg-surface-950 px-2.5 py-1 text-xs text-zinc-200 focus:border-accent focus:outline-none"
            aria-label="Model tier"
          >
            <option value="small">small (Groq)</option>
            <option value="mid">mid (NIM)</option>
            <option value="large">large (Claude)</option>
          </select>

          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="rounded-lg border border-zinc-800 bg-surface-950 px-2.5 py-1 text-xs text-zinc-200 focus:border-accent focus:outline-none"
            aria-label="Top K chunks"
          >
            <option value={3}>top_k: 3</option>
            <option value={5}>top_k: 5</option>
            <option value={8}>top_k: 8</option>
            <option value={10}>top_k: 10</option>
          </select>

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-zinc-800 bg-surface-950 px-2.5 py-1 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={verifyGrounding}
              onChange={(e) => setVerifyGrounding(e.target.checked)}
              className="accent-accent"
            />
            <span>Grounding</span>
          </label>
        </div>
      </div>

      {/* Scope indicator */}
      <div className="flex items-center justify-between border-b border-zinc-800/60 bg-surface-950/60 px-5 py-2 text-[11px] text-zinc-400">
        <span>
          {selectedDocIds.length > 0
            ? `Searching ${selectedDocIds.length} selected document${selectedDocIds.length === 1 ? '' : 's'}`
            : `Searching all ${totalDocuments} uploaded document${totalDocuments === 1 ? '' : 's'}`}
        </span>
        {selectedDocIds.length > 0 && (
          <button
            type="button"
            onClick={onClearFilter}
            className="text-accent hover:underline"
          >
            Clear filter
          </button>
        )}
      </div>

      {/* Message Stream */}
      <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
        {turns.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <BookOpen className="h-9 w-9 text-zinc-700" />
            <p className="mt-3 text-sm font-medium text-zinc-300">
              Ask a question about your uploaded documents
            </p>
            <p className="mt-1 max-w-sm text-xs text-zinc-500">
              Every answer includes clickable page-level citations, a grounding confidence score,
              and prompt-injection guard checks.
            </p>
          </div>
        ) : (
          turns.map((turn) => {
            const resp = turn.response;
            const injectionWarn = resp ? hasInjectionWarning(resp) : false;
            const grounding = resp?.grounding;
            const isNotFound =
              resp?.answer.trim().toLowerCase() === 'not found in the uploaded documents.';

            return (
              <div key={turn.id} className="space-y-3">
                {/* User Message */}
                <div className="flex items-start justify-end gap-2.5">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-accent/20 px-4 py-2.5 text-sm text-zinc-100 ring-1 ring-accent/30">
                    {turn.query}
                  </div>
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-surface-800 text-zinc-300">
                    <User className="h-3.5 w-3.5" />
                  </div>
                </div>

                {/* Assistant Response */}
                <div className="flex items-start gap-2.5">
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-accent/15 text-accent ring-1 ring-accent/30">
                    <Bot className="h-3.5 w-3.5" />
                  </div>

                  <div className="min-w-0 max-w-[90%] flex-1 space-y-2.5">
                    {turn.error ? (
                      <div className="flex items-start gap-2 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-300">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{turn.error}</span>
                      </div>
                    ) : !resp ? (
                      <div className="flex items-center gap-2 rounded-xl border border-zinc-800 bg-surface-950 px-4 py-3 text-xs text-zinc-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                        <span>Running hybrid retrieval, rerank, and grounding check...</span>
                      </div>
                    ) : (
                      <div className="rounded-2xl rounded-tl-sm border border-zinc-800 bg-surface-950/90 p-4">
                        {/* Security & Grounding Badges */}
                        <div className="mb-2.5 flex flex-wrap items-center gap-2">
                          {grounding && (
                            <span
                              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                                grounding.is_grounded
                                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                                  : 'border-red-500/30 bg-red-500/10 text-red-300'
                              }`}
                              title={grounding.rationale}
                            >
                              {grounding.is_grounded ? (
                                <ShieldCheck className="h-3 w-3" />
                              ) : (
                                <AlertCircle className="h-3 w-3" />
                              )}
                              {grounding.is_grounded ? 'Grounded' : 'Ungrounded'}{' '}
                              {Math.round(grounding.confidence * 100)}%
                            </span>
                          )}

                          {injectionWarn && (
                            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
                              <ShieldAlert className="h-3 w-3" />
                              Injection Warning
                            </span>
                          )}

                          <span className="forge-badge font-mono text-[10px]">
                            {resp.provider || resp.model_tier}
                          </span>
                        </div>

                        {/* Injection Detail Banner */}
                        {injectionWarn && grounding?.rationale && (
                          <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
                            <span>{grounding.rationale}</span>
                          </div>
                        )}

                        {/* Answer Body */}
                        <p
                          className={`whitespace-pre-wrap text-sm leading-relaxed ${
                            isNotFound ? 'italic text-zinc-400' : 'text-zinc-100'
                          }`}
                        >
                          {resp.answer}
                        </p>

                        {/* Unsupported claims list */}
                        {grounding && grounding.unsupported_claims.length > 0 && (
                          <div className="mt-3 rounded-lg border border-red-500/20 bg-red-500/5 px-3 py-2 text-[11px] text-red-300">
                            <p className="font-medium">Unsupported claims flagged:</p>
                            <ul className="mt-1 list-inside list-disc space-y-0.5">
                              {grounding.unsupported_claims.map((claim, idx) => (
                                <li key={idx}>{claim}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {/* Citations */}
                        {resp.citations.length > 0 && (
                          <div className="mt-4 space-y-2 border-t border-zinc-800/70 pt-3">
                            <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                              Citations ({resp.citations.length})
                            </p>
                            <div className="flex flex-wrap gap-1.5">
                              {resp.citations.map((citation) => {
                                const key = `${turn.id}-${citation.chunk_id}`;
                                return (
                                  <button
                                    key={key}
                                    type="button"
                                    onClick={() => onOpenCitation(citation)}
                                    className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700/80 bg-surface-900 px-2.5 py-1 text-left text-[11px] text-zinc-200 transition hover:border-accent/60 hover:bg-accent/10 hover:text-accent"
                                    title={`Click to inspect chunk on page ${citation.page_number}`}
                                  >
                                    <CheckCircle2 className="h-3 w-3 shrink-0 text-accent" />
                                    <span className="max-w-[160px] truncate font-medium">
                                      {citation.filename || citation.document_id}
                                    </span>
                                    <span className="font-mono text-zinc-400">
                                      p.{citation.page_number}
                                    </span>
                                    <span className="font-mono text-[10px] text-zinc-500">
                                      ({citation.score.toFixed(2)})
                                    </span>
                                  </button>
                                );
                              })}
                            </div>

                            {/* Inline snippet previews */}
                            <div className="space-y-1.5 pt-1">
                              {resp.citations.slice(0, 3).map((citation) => (
                                <button
                                  key={`snip-${turn.id}-${citation.chunk_id}`}
                                  type="button"
                                  onClick={() => onOpenCitation(citation)}
                                  className="block w-full rounded-lg border border-zinc-800/80 bg-surface-900/60 px-3 py-2 text-left text-[11px] transition hover:border-accent/40"
                                >
                                  <span className="font-mono text-accent">
                                    {citation.filename || citation.document_id} · p.{citation.page_number}
                                  </span>
                                  <p className="mt-1 line-clamp-2 text-zinc-400">
                                    &ldquo;{citation.excerpt}&rdquo;
                                  </p>
                                </button>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Telemetry footer */}
                        <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-zinc-800/60 pt-2 font-mono text-[10px] text-zinc-500">
                          <span>{resp.latency_ms.toFixed(0)} ms</span>
                          <span>{resp.usage.total_tokens} tok</span>
                          <span>${resp.cost_usd.toFixed(5)}</span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Input Composer */}
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="flex items-center gap-2 border-t border-zinc-800/80 bg-surface-900 px-4 py-3"
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={
            totalDocuments === 0
              ? 'Upload a document first, then ask a question...'
              : 'Ask anything grounded in your uploaded documents...'
          }
          className="forge-input"
          disabled={submitting}
        />
        <button
          type="submit"
          disabled={submitting || !query.trim()}
          className="forge-btn-primary shrink-0"
        >
          {submitting ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Send className="h-4 w-4" />
          )}
          <span className="hidden sm:inline">Ask</span>
        </button>
      </form>
    </div>
  );
}
