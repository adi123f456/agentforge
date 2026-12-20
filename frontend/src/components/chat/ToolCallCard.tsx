/**
 * Expandable card rendering a single ReAct tool invocation with arguments,
 * latency badge, approval indicator, and structured output or error details.
 */

import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  ShieldAlert,
  Wrench,
} from 'lucide-react';
import type { ToolCallRecord } from '../../types/api';

interface ToolCallCardProps {
  call: ToolCallRecord;
  defaultExpanded?: boolean;
}

function formatJson(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export function ToolCallCard({ call, defaultExpanded = false }: ToolCallCardProps) {
  const [expanded, setExpanded] = useState(defaultExpanded || Boolean(call.error));
  const isError = Boolean(call.error);
  const isPendingApproval = call.requires_approval && Boolean(call.approval_id) && call.output === undefined && !isError;

  return (
    <div
      className={`rounded-lg border text-xs transition ${
        isError
          ? 'border-red-500/40 bg-red-500/5'
          : isPendingApproval
            ? 'border-amber-500/40 bg-amber-500/5'
            : 'border-zinc-800 bg-surface-950/80'
      }`}
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left hover:bg-surface-850/60"
      >
        <div className="flex min-w-0 items-center gap-2">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
          )}
          <Wrench className="h-3.5 w-3.5 shrink-0 text-accent" />
          <span className="truncate font-mono font-medium text-zinc-100">{call.tool_name}</span>
          {call.requires_approval && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
              <ShieldAlert className="h-2.5 w-2.5" />
              HITL
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {call.latency_ms > 0 && (
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-zinc-500">
              <Clock className="h-2.5 w-2.5" />
              {call.latency_ms.toFixed(0)}ms
            </span>
          )}
          {isError ? (
            <AlertTriangle className="h-3.5 w-3.5 text-red-400" />
          ) : isPendingApproval ? (
            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
          )}
        </div>
      </button>

      {expanded && (
        <div className="space-y-2 border-t border-zinc-800/80 px-3 py-2.5">
          <div>
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              Arguments
            </div>
            <pre className="max-h-40 overflow-auto rounded-md bg-surface-900 p-2 font-mono text-[11px] leading-relaxed text-zinc-300">
              {formatJson(call.arguments)}
            </pre>
          </div>

          {isError && (
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-red-400">
                Error
              </div>
              <div className="rounded-md border border-red-500/20 bg-red-500/10 p-2 font-mono text-[11px] text-red-200">
                {call.error}
              </div>
            </div>
          )}

          {call.output !== undefined && call.output !== null && !isError && (
            <div>
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-emerald-400">
                Result
              </div>
              <pre className="max-h-56 overflow-auto rounded-md bg-surface-900 p-2 font-mono text-[11px] leading-relaxed text-zinc-200">
                {formatJson(call.output)}
              </pre>
            </div>
          )}

          {isPendingApproval && call.approval_id && (
            <div className="rounded-md border border-amber-500/20 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
              Paused awaiting review (<span className="font-mono">{call.approval_id}</span>)
            </div>
          )}
        </div>
      )}
    </div>
  );
}
