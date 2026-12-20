import { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Layers,
  Loader2,
  ShieldAlert,
  X,
} from 'lucide-react';
import { api, ApiClientError } from '../../lib/api';
import type { DocumentChunk, DocumentResponse, PaginatedResponse } from '../../types/api';

interface ChunkViewerDrawerProps {
  document: DocumentResponse | null;
  highlightChunkId?: string | null;
  onClose: () => void;
}

const PAGE_LIMIT = 10;

export function ChunkViewerDrawer({
  document,
  highlightChunkId,
  onClose,
}: ChunkViewerDrawerProps) {
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const highlightedRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setOffset(0);
  }, [document?.id]);

  useEffect(() => {
    if (!document) {
      setChunks([]);
      setTotal(0);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);

    const loadChunks = async () => {
      try {
        const res = await api.get<PaginatedResponse<DocumentChunk>>(
          `/api/rag/documents/${document.id}/chunks?limit=${PAGE_LIMIT}&offset=${offset}`,
          controller.signal,
        );
        if (controller.signal.aborted) return;

        // When jumping from a citation, locate the page containing the cited chunk
        if (
          highlightChunkId &&
          offset === 0 &&
          !res.items.some((c) => c.id === highlightChunkId) &&
          res.total > res.items.length
        ) {
          let searchOffset = PAGE_LIMIT;
          while (searchOffset < res.total && !controller.signal.aborted) {
            const pageRes = await api.get<PaginatedResponse<DocumentChunk>>(
              `/api/rag/documents/${document.id}/chunks?limit=100&offset=${searchOffset}`,
              controller.signal,
            );
            const foundIdx = pageRes.items.findIndex((c) => c.id === highlightChunkId);
            if (foundIdx !== -1) {
              const targetOffset =
                Math.floor((searchOffset + foundIdx) / PAGE_LIMIT) * PAGE_LIMIT;
              setOffset(targetOffset);
              return;
            }
            if (pageRes.items.length === 0) break;
            searchOffset += pageRes.items.length;
          }
        }

        setChunks(res.items);
        setTotal(res.total);
      } catch (err: unknown) {
        if (controller.signal.aborted) return;
        if (err instanceof ApiClientError) {
          setError(err.message);
        } else {
          setError(err instanceof Error ? err.message : 'Failed to load chunks.');
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    };

    void loadChunks();

    return () => controller.abort();
  }, [document, offset, highlightChunkId]);

  useEffect(() => {
    if (highlightChunkId && highlightedRef.current) {
      highlightedRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [highlightChunkId, chunks]);

  if (!document) return null;

  const canPrev = offset > 0;
  const canNext = offset + PAGE_LIMIT < total;
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + chunks.length, total);

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="fixed inset-0 bg-black/70 backdrop-blur-sm"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        role="dialog"
        aria-label={`Chunks for ${document.filename}`}
        className="relative z-10 flex h-full w-full max-w-xl flex-col border-l border-zinc-800 bg-surface-900 shadow-2xl"
      >
        <header className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-accent">
              <Layers className="h-3.5 w-3.5" />
              <span>Chunk Inspector</span>
            </div>
            <h2 className="mt-1 truncate text-base font-semibold text-zinc-100">
              {document.filename}
            </h2>
            <p className="text-xs text-zinc-500">
              {document.page_count} pages · {total} indexed chunks
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-surface-800 hover:text-zinc-100"
            aria-label="Close chunk viewer"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-3 overflow-y-auto px-5 py-4">
          {loading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-sm text-zinc-400">
              <Loader2 className="h-4 w-4 animate-spin text-accent" />
              <span>Loading chunks...</span>
            </div>
          ) : error ? (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
              {error}
            </div>
          ) : chunks.length === 0 ? (
            <p className="py-12 text-center text-sm text-zinc-500">No chunks found for this document.</p>
          ) : (
            chunks.map((chunk) => {
              const isHighlighted = highlightChunkId === chunk.id;
              const flagged = Boolean(chunk.metadata?.injection_flagged);
              const findings = Array.isArray(chunk.metadata?.injection_findings)
                ? (chunk.metadata.injection_findings as string[])
                : [];
              const charStart = chunk.metadata?.char_start;
              const charEnd = chunk.metadata?.char_end;

              return (
                <div
                  key={chunk.id}
                  ref={isHighlighted ? highlightedRef : null}
                  className={`rounded-xl border p-4 transition ${
                    isHighlighted
                      ? 'border-accent bg-accent/10 ring-1 ring-accent/40'
                      : flagged
                        ? 'border-amber-500/40 bg-amber-500/5'
                        : 'border-zinc-800 bg-surface-950/80'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/70 pb-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="forge-badge font-mono text-[11px]">
                        #{chunk.chunk_index}
                      </span>
                      <span className="forge-badge font-mono text-[11px] text-accent">
                        p.{chunk.page_number}
                      </span>
                      {typeof charStart === 'number' && typeof charEnd === 'number' && (
                        <span className="font-mono text-[11px] text-zinc-500">
                          chars {charStart}–{charEnd}
                        </span>
                      )}
                    </div>
                    {flagged && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                        <ShieldAlert className="h-3 w-3" />
                        Injection flagged
                      </span>
                    )}
                  </div>

                  <p className="mt-3 whitespace-pre-wrap break-words text-xs leading-relaxed text-zinc-200">
                    {chunk.content}
                  </p>

                  {findings.length > 0 && (
                    <div className="mt-3 rounded-lg border border-amber-500/20 bg-amber-500/5 px-2.5 py-2 text-[11px] text-amber-200">
                      <p className="font-medium">Security findings:</p>
                      <ul className="mt-1 list-inside list-disc space-y-0.5 text-amber-300/90">
                        {findings.map((finding, idx) => (
                          <li key={idx}>{finding}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        <footer className="flex items-center justify-between border-t border-zinc-800 px-5 py-3">
          <span className="text-xs text-zinc-400">
            Showing {rangeStart}–{rangeEnd} of {total}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_LIMIT))}
              disabled={!canPrev || loading}
              className="forge-btn-ghost px-2.5 py-1 text-xs disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              onClick={() => setOffset((prev) => prev + PAGE_LIMIT)}
              disabled={!canNext || loading}
              className="forge-btn-ghost px-2.5 py-1 text-xs disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </footer>
      </aside>
    </div>
  );
}
