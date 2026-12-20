/**
 * HITL approval card with JSON argument inspector, paused-state preview,
 * and inline Approve / Reject / Edit Args controls with reviewer note.
 */

import { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Edit3,
  Loader2,
  MessageSquare,
  XCircle,
} from 'lucide-react';
import type { ApprovalActionRequest, ApprovalRecord } from '../../types/api';
import { resolveRiskLevel, RiskBadge, StatusBadge } from './RiskBadge';

interface ApprovalCardProps {
  approval: ApprovalRecord;
  busy: boolean;
  onAction: (approvalId: string, payload: ApprovalActionRequest) => Promise<void>;
}

function formatTimestamp(iso?: string | null): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function ApprovalCard({ approval, busy, onAction }: ApprovalCardProps) {
  const riskLevel = resolveRiskLevel(approval);
  const isPending = approval.status === 'pending';

  const [showPausedState, setShowPausedState] = useState(false);
  const [note, setNote] = useState(approval.reviewer_note ?? '');
  const [editMode, setEditMode] = useState(false);
  const [editedArgsText, setEditedArgsText] = useState(() =>
    JSON.stringify(approval.edited_args ?? approval.tool_args, null, 2),
  );
  const [jsonError, setJsonError] = useState<string | null>(null);

  const handleDecision = async (action: 'approve' | 'reject') => {
    setJsonError(null);
    await onAction(approval.id, {
      action,
      reviewer_note: note.trim() || undefined,
    });
  };

  const handleSaveEdit = async () => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(editedArgsText);
    } catch (err) {
      setJsonError(err instanceof Error ? err.message : 'Invalid JSON payload.');
      return;
    }

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      setJsonError('Edited tool arguments must be a JSON object (e.g. {"key": "value"}).');
      return;
    }

    setJsonError(null);
    await onAction(approval.id, {
      action: 'edit',
      edited_args: parsed as Record<string, unknown>,
      reviewer_note: note.trim() || undefined,
    });
    setEditMode(false);
  };

  return (
    <article className="forge-card overflow-hidden">
      <div className="flex flex-col gap-3 border-b border-zinc-800/80 p-5 sm:flex-row sm:items-start sm:justify-between">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-sm font-semibold text-zinc-100">
              {approval.tool_name}
            </span>
            <RiskBadge level={riskLevel} />
            <StatusBadge status={approval.status} />
          </div>
          <p className="text-sm text-zinc-300">{approval.reason || 'Human review required before execution.'}</p>
          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
            <span className="font-mono">id: {approval.id.slice(0, 8)}</span>
            {approval.conversation_id && (
              <span className="font-mono">conv: {approval.conversation_id.slice(0, 8)}</span>
            )}
            <span>Created {formatTimestamp(approval.created_at)}</span>
            {approval.resolved_at && <span>Resolved {formatTimestamp(approval.resolved_at)}</span>}
          </div>
        </div>
      </div>

      <div className="space-y-4 p-5">
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-zinc-500">
              <Code2 className="h-3.5 w-3.5" />
              <span>Original Tool Arguments</span>
            </div>
            <pre className="max-h-56 overflow-auto rounded-lg border border-zinc-800 bg-surface-950 p-3 font-mono text-xs leading-relaxed text-zinc-200">
              {JSON.stringify(approval.tool_args, null, 2)}
            </pre>
          </div>

          {approval.edited_args ? (
            <div className="space-y-1.5">
              <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-indigo-400">
                <Edit3 className="h-3.5 w-3.5" />
                <span>Edited Arguments (Applied on Resume)</span>
              </div>
              <pre className="max-h-56 overflow-auto rounded-lg border border-indigo-500/30 bg-indigo-950/20 p-3 font-mono text-xs leading-relaxed text-indigo-200">
                {JSON.stringify(approval.edited_args, null, 2)}
              </pre>
            </div>
          ) : editMode && isPending ? (
            <div className="space-y-1.5">
              <label
                htmlFor={`edit-args-${approval.id}`}
                className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-indigo-400"
              >
                <Edit3 className="h-3.5 w-3.5" />
                <span>Edit Tool Arguments (JSON)</span>
              </label>
              <textarea
                id={`edit-args-${approval.id}`}
                rows={7}
                value={editedArgsText}
                onChange={(e) => setEditedArgsText(e.target.value)}
                className="forge-input max-h-56 font-mono text-xs leading-relaxed"
                spellCheck={false}
              />
              {jsonError && <p className="text-xs text-rose-400">{jsonError}</p>}
            </div>
          ) : (
            <div className="flex flex-col justify-between rounded-lg border border-zinc-800/80 bg-surface-950/60 p-3.5">
              <div className="space-y-1">
                <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">
                  Reviewer Note
                </p>
                <p className="text-sm text-zinc-300">
                  {approval.reviewer_note || (isPending ? 'No note added yet.' : 'No reviewer note recorded.')}
                </p>
              </div>
              <p className="mt-3 text-xs text-zinc-500">
                {isPending
                  ? 'Paused execution state is persisted in Postgres and resumes safely after decision.'
                  : `Decision finalized with status "${approval.status}".`}
              </p>
            </div>
          )}
        </div>

        {/* Collapsible paused state preview */}
        <div className="rounded-lg border border-zinc-800/80 bg-surface-950/50">
          <button
            type="button"
            onClick={() => setShowPausedState((prev) => !prev)}
            className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-zinc-300 transition hover:text-zinc-100"
          >
            <span className="flex items-center gap-1.5">
              {showPausedState ? (
                <ChevronDown className="h-3.5 w-3.5 text-zinc-500" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5 text-zinc-500" />
              )}
              Paused Execution State Preview
            </span>
            <span className="font-mono text-[11px] text-zinc-500">
              {Object.keys(approval.paused_state ?? {}).length} keys
            </span>
          </button>
          {showPausedState && (
            <div className="border-t border-zinc-800/80 p-3">
              <pre className="max-h-64 overflow-auto font-mono text-xs leading-relaxed text-zinc-300">
                {JSON.stringify(approval.paused_state ?? {}, null, 2)}
              </pre>
            </div>
          )}
        </div>

        {/* Pending reviewer action bar */}
        {isPending && (
          <div className="space-y-3 border-t border-zinc-800/80 pt-4">
            <div className="space-y-1.5">
              <label
                htmlFor={`note-${approval.id}`}
                className="flex items-center gap-1.5 text-xs font-medium text-zinc-400"
              >
                <MessageSquare className="h-3.5 w-3.5" />
                <span>Reviewer note (optional)</span>
              </label>
              <input
                id={`note-${approval.id}`}
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Document why you approved, rejected, or modified arguments..."
                className="forge-input"
                disabled={busy}
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              {editMode ? (
                <>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setEditMode(false);
                      setJsonError(null);
                      setEditedArgsText(JSON.stringify(approval.tool_args, null, 2));
                    }}
                    className="forge-btn-ghost"
                  >
                    Cancel Edit
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleSaveEdit()}
                    className="forge-btn-primary"
                  >
                    {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Edit3 className="h-4 w-4" />}
                    Save Edited Args & Resume
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDecision('reject')}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-2 text-sm font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <XCircle className="h-4 w-4" />}
                    Reject
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => setEditMode(true)}
                    className="forge-btn-ghost"
                  >
                    <Edit3 className="h-4 w-4" />
                    Edit Args
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDecision('approve')}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}
                    Approve
                  </button>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </article>
  );
}
