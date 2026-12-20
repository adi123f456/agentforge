/**
 * Inline Human-in-the-Loop approval card displayed when a ReAct run pauses on
 * a risky tool call (`requires_approval=true`). Links directly to `/approvals`.
 */

import { Link } from 'react-router-dom';
import { ArrowRight, ShieldAlert } from 'lucide-react';

export interface PendingApprovalNotice {
  run_id: string;
  approval_id: string;
  tool_name: string;
  tool_args: Record<string, unknown>;
  reason: string;
}

interface ApprovalBannerProps {
  notice: PendingApprovalNotice;
}

export function ApprovalBanner({ notice }: ApprovalBannerProps) {
  return (
    <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-amber-500/40 bg-amber-500/15 text-amber-300">
            <ShieldAlert className="h-4 w-4" />
          </div>
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h4 className="text-sm font-semibold text-amber-200">Approval Required</h4>
              <span className="rounded-full border border-amber-500/30 bg-surface-950/70 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                {notice.tool_name}
              </span>
            </div>
            <p className="text-xs leading-relaxed text-amber-100/80">{notice.reason}</p>
            <div className="text-[11px] text-amber-200/70">
              Approval ID: <span className="font-mono">{notice.approval_id}</span>
            </div>
          </div>
        </div>

        <Link
          to="/approvals"
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
        >
          Review in Approvals
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      <pre className="mt-3 max-h-36 overflow-auto rounded-lg border border-amber-500/20 bg-surface-950/80 p-2.5 font-mono text-[11px] text-zinc-200">
        {JSON.stringify(notice.tool_args, null, 2)}
      </pre>
    </div>
  );
}
