import { useCallback, useEffect, useState } from 'react';
import { FileText, RefreshCw, ShieldCheck } from 'lucide-react';
import { api, ApiClientError } from '../lib/api';
import type { Citation, DocumentResponse, PaginatedResponse } from '../types/api';
import { ChunkViewerDrawer } from '../components/rag/ChunkViewerDrawer';
import { DocumentLibrary } from '../components/rag/DocumentLibrary';
import { DocumentUploadZone } from '../components/rag/DocumentUploadZone';
import { RagChatPanel } from '../components/rag/RagChatPanel';

export function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [inspectDoc, setInspectDoc] = useState<DocumentResponse | null>(null);
  const [highlightChunkId, setHighlightChunkId] = useState<string | null>(null);

  const fetchDocuments = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = await api.get<PaginatedResponse<DocumentResponse>>(
        '/api/rag/documents?limit=100&offset=0',
        signal,
      );
      setDocuments(res.items);
    } catch (err: unknown) {
      if (signal?.aborted) return;
      if (err instanceof ApiClientError) {
        setLoadError(err.message);
      } else {
        setLoadError(err instanceof Error ? err.message : 'Unable to fetch documents.');
      }
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void fetchDocuments(controller.signal);
    return () => controller.abort();
  }, [fetchDocuments]);

  const handleUploaded = (doc: DocumentResponse) => {
    setDocuments((prev) => [doc, ...prev.filter((item) => item.id !== doc.id)]);
  };

  const handleDelete = async (docId: string) => {
    await api.delete<void>(`/api/rag/documents/${docId}`);
    setDocuments((prev) => prev.filter((item) => item.id !== docId));
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    if (inspectDoc?.id === docId) {
      setInspectDoc(null);
      setHighlightChunkId(null);
    }
  };

  const handleToggleSelect = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const handleInspectChunks = (doc: DocumentResponse) => {
    setHighlightChunkId(null);
    setInspectDoc(doc);
  };

  const handleOpenCitation = (citation: Citation) => {
    const match = documents.find((doc) => doc.id === citation.document_id);
    if (match) {
      setHighlightChunkId(citation.chunk_id);
      setInspectDoc(match);
    }
  };

  const flaggedDocsCount = documents.filter((d) => Boolean(d.metadata?.injection_flagged)).length;
  const totalChunks = documents.reduce((acc, doc) => acc + doc.chunk_count, 0);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <header className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 sm:flex-row sm:items-end">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-accent">
            <FileText className="h-3.5 w-3.5" />
            <span>Hybrid RAG Workspace</span>
          </div>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-zinc-50">
            Documents &amp; Grounded Q&amp;A
          </h1>
          <p className="mt-1 text-sm text-zinc-400">
            Upload PDF, TXT, or Markdown files, inspect indexed chunks, and ask strictly cited
            questions protected by prompt-injection guards and grounding checks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="forge-badge font-mono">
            {documents.length} docs · {totalChunks} chunks
          </span>
          {flaggedDocsCount > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-xs font-medium text-amber-300">
              <ShieldCheck className="h-3 w-3" />
              {flaggedDocsCount} guard-flagged
            </span>
          )}
          <button
            type="button"
            onClick={() => void fetchDocuments()}
            className="forge-btn-ghost px-3 py-1.5 text-xs"
            disabled={loading}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </header>

      {loadError && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {loadError}
        </div>
      )}

      {/* Main Split Workspace */}
      <div className="grid gap-6 xl:grid-cols-12">
        {/* Left Column: Upload & Document Library */}
        <section className="space-y-5 xl:col-span-5">
          <DocumentUploadZone onUploaded={handleUploaded} />

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-zinc-100">Document Library</h2>
              {selectedDocIds.length > 0 && (
                <span className="text-xs text-accent">
                  {selectedDocIds.length} filtered for Q&amp;A
                </span>
              )}
            </div>

            <DocumentLibrary
              documents={documents}
              loading={loading}
              selectedDocIds={selectedDocIds}
              onToggleSelect={handleToggleSelect}
              onInspectChunks={handleInspectChunks}
              onDelete={handleDelete}
            />
          </div>
        </section>

        {/* Right Column: Interactive RAG Chat */}
        <section className="xl:col-span-7">
          <RagChatPanel
            selectedDocIds={selectedDocIds}
            totalDocuments={documents.length}
            onClearFilter={() => setSelectedDocIds([])}
            onOpenCitation={handleOpenCitation}
          />
        </section>
      </div>

      {/* Slide-over Chunk Viewer Drawer */}
      <ChunkViewerDrawer
        document={inspectDoc}
        highlightChunkId={highlightChunkId}
        onClose={() => {
          setInspectDoc(null);
          setHighlightChunkId(null);
        }}
      />
    </div>
  );
}
