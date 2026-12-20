import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { AlertCircle, CheckCircle2, FileUp, Loader2 } from 'lucide-react';
import { api, ApiClientError } from '../../lib/api';
import type { DocumentResponse } from '../../types/api';

const ACCEPTED_EXTENSIONS = ['.pdf', '.txt', '.md'];
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

interface DocumentUploadZoneProps {
  onUploaded: (document: DocumentResponse) => void;
}

export function DocumentUploadZone({ onUploaded }: DocumentUploadZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUploaded, setLastUploaded] = useState<string | null>(null);

  const validateFile = (file: File): string | null => {
    const lower = file.name.toLowerCase();
    const validExt = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!validExt) {
      return `Unsupported file type. Allowed: ${ACCEPTED_EXTENSIONS.join(', ')}.`;
    }
    if (file.size === 0) {
      return 'Selected file is empty.';
    }
    if (file.size > MAX_SIZE_BYTES) {
      return 'File exceeds the 10 MB upload limit.';
    }
    return null;
  };

  const uploadFile = async (file: File) => {
    const validationError = validateFile(file);
    if (validationError) {
      setError(validationError);
      setLastUploaded(null);
      return;
    }

    setError(null);
    setLastUploaded(null);
    setUploading(true);

    try {
      const formData = new FormData();
      formData.append('file', file);
      const created = await api.post<DocumentResponse>('/api/rag/documents', formData);
      setLastUploaded(`${created.filename} (${created.page_count}p · ${created.chunk_count} chunks)`);
      onUploaded(created);
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : 'Upload failed.');
      }
    } finally {
      setUploading(false);
      if (inputRef.current) {
        inputRef.current.value = '';
      }
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void uploadFile(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      void uploadFile(file);
    }
  };

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        onClick={() => !uploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className={`forge-card flex cursor-pointer flex-col items-center justify-center border-2 border-dashed px-6 py-8 text-center transition ${
          isDragging
            ? 'border-accent bg-accent/10'
            : 'border-zinc-700/80 hover:border-accent/60 hover:bg-surface-850'
        } ${uploading ? 'cursor-wait opacity-80' : ''}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
          className="hidden"
          onChange={handleFileChange}
          disabled={uploading}
        />

        <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent/15 text-accent ring-1 ring-accent/30">
          {uploading ? (
            <Loader2 className="h-5 w-5 animate-spin" />
          ) : (
            <FileUp className="h-5 w-5" />
          )}
        </div>

        <p className="mt-3 text-sm font-medium text-zinc-100">
          {uploading ? 'Parsing, chunking, and indexing...' : 'Drop a PDF, TXT, or MD file here'}
        </p>
        <p className="mt-1 text-xs text-zinc-400">
          or click to browse · Max 10 MB · Auto-scanned for prompt injections
        </p>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {lastUploaded && !error && (
        <div className="flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
          <span>Indexed {lastUploaded}</span>
        </div>
      )}
    </div>
  );
}
