import { useState } from 'react';
import {
  AlertTriangle,
  CheckSquare,
  FileText,
  Layers,
  Loader2,
  ShieldAlert,
  Square,
  Trash2,
} from 'lucide-react';
import type { DocumentResponse } from '../../types/api';

interface DocumentLibraryProps {
  documents: DocumentResponse[];
  loading: boolean;
  selectedDocIds: string[];
  onToggleSelect: (docId: string) => void;
  onInspectChunks: (doc: DocumentResponse) => void;
  onDelete: (docId: string) => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function statusBadgeClasses(status: DocumentResponse['status']): string {
  if (status === 'ready') {
    return 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300';
  }
  if (status === 'processing') {
    return 'border-amber-500/30 bg-amber-500/10 text-amber-300';
  }
  return 'border-red-500/30 bg-red-500/10 text-red-300';
}

export function DocumentLibrary({
  documents,
  loading,
  selectedDocIds,
  onToggleSelect,
  onInspectChunks,
  onDelete,
}: DocumentLibraryProps) {
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleDelete = async (doc: DocumentResponse) => {
    const confirmed = window.confirm(`Delete "${doc.filename}" and all ${doc.chunk_count} indexed chunks?`);
    if (!confirmed) return;
    setDeletingId(doc.id);
    try {
      await onDelete(doc.id);
    } finally {
      setDeletingId(null);
    }
  };

  if (loading) {
    return (
      <div className="forge-card flex items-center justify-center gap-2 p-8 text-sm text-zinc-400">
        <Loader2 className="h-4 w-4 animate-spin text-accent" />
        <span>Loading document library...</span>
      </div>
    );
  }

  if (documents.length === 0) {
    return (
      <div className="forge-card flex flex-col items-center justify-center px-6 py-10 text-center">
        <FileText className="h-8 w-8 text-zinc-600" />
        <p className="mt-3 text-sm font-medium text-zinc-300">No documents uploaded yet</p>
        <p className="mt-1 text-xs text-zinc-500">
          Upload a PDF, TXT, or Markdown file above to enable grounded hybrid RAG search.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-2.5">
      {documents.map((doc) => {
        const isSelected = selectedDocIds.includes(doc.id);
        const injectionFlagged = Boolean(doc.metadata?.injection_flagged);
        const flaggedCount = Number(doc.metadata?.flagged_chunk_count ?? 0);

        return (
          <div
            key={doc.id}
            className={`forge-card p-3.5 transition ${
              isSelected ? 'border-accent/60 bg-accent/5' : 'hover:border-zinc-700'
            }`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex min-w-0 items-start gap-2.5">
                <button
                  type="button"
                  onClick={() => onToggleSelect(doc.id)}
                  className="mt-0.5 shrink-0 text-zinc-400 transition hover:text-accent"
                  title={isSelected ? 'Remove from query filter' : 'Filter Q&A to this document'}
                  aria-label={isSelected ? `Deselect ${doc.filename}` : `Select ${doc.filename}`}
                >
                  {isSelected ? (
                    <CheckSquare className="h-4 w-4 text-accent" />
                  ) : (
                    <Square className="h-4 w-4" />
                  )}
                </button>

                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-zinc-100" title={doc.filename}>
                    {doc.filename}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <span
                      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${statusBadgeClasses(
                        doc.status,
                      )}`}
                    >
                      {doc.status}
                    </span>
                    <span className="forge-badge font-mono text-[11px]">
                      {doc.page_count} {doc.page_count === 1 ? 'page' : 'pages'}
                    </span>
                    <span className="forge-badge font-mono text-[11px]">
                      {doc.chunk_count} {doc.chunk_count === 1 ? 'chunk' : 'chunks'}
                    </span>
                    <span className="text-[11px] text-zinc-500">{formatBytes(doc.file_size)}</span>
                    {injectionFlagged && (
                      <span
                        className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300"
                        title="Prompt-injection patterns detected in document text and neutralized inside untrusted delimiters."
                      >
                        <ShieldAlert className="h-3 w-3" />
                        {flaggedCount > 0 ? `${flaggedCount} flagged` : 'Guard alert'}
                      </span>
                    )}
                    {doc.status === 'failed' && (
                      <span className="inline-flex items-center gap-1 text-[11px] text-red-300">
                        <AlertTriangle className="h-3 w-3" />
                        Index failed
                      </span>
                    )}
                  </div>
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => onInspectChunks(doc)}
                  className="forge-btn-ghost px-2.5 py-1 text-xs"
                  title="Inspect indexed chunks"
                >
                  <Layers className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Chunks</span>
                </button>
                <button
                  type="button"
                  onClick={() => void handleDelete(doc)}
                  disabled={deletingId === doc.id}
                  className="inline-flex items-center justify-center rounded-lg border border-zinc-800 bg-surface-900 p-1.5 text-zinc-400 transition hover:border-red-500/40 hover:bg-red-500/10 hover:text-red-300 disabled:opacity-50"
                  title="Delete document"
                  aria-label={`Delete ${doc.filename}`}
                >
                  {deletingId === doc.id ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Trash2 className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
