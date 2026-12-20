/**
 * Risk level and HITL approval status badges plus client-side risk resolution.
 */

import { AlertTriangle, CheckCircle2, Clock, Edit3, ShieldAlert, ShieldCheck, XCircle } from 'lucide-react';
import type { ApprovalRecord, ApprovalStatus } from '../../types/api';

export type RiskLevel = 'low' | 'medium' | 'high' | 'critical';

const FALLBACK_RISK_MAP: Record<string, RiskLevel> = {
  calculator: 'low',
  rag_search: 'low',
  db_read: 'low',
  web_search: 'low',
  http_post: 'medium',
  publish_webhook: 'medium',
  file_write: 'medium',
  send_email_draft: 'high',
  send_email: 'high',
  delete_record: 'critical',
  execute_sql: 'critical',
  shell_exec: 'critical',
  update_billing: 'critical',
};

export function resolveRiskLevel(approval: ApprovalRecord): RiskLevel {
  const fromState = approval.paused_state?.risk_level;
  if (fromState === 'low' || fromState === 'medium' || fromState === 'high' || fromState === 'critical') {
    return fromState;
  }
  return FALLBACK_RISK_MAP[approval.tool_name.toLowerCase()] ?? 'high';
}

const RISK_STYLES: Record<RiskLevel, { classes: string; label: string; Icon: typeof ShieldCheck }> = {
  low: {
    classes: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
    label: 'Low Risk',
    Icon: ShieldCheck,
  },
  medium: {
    classes: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
    label: 'Medium Risk',
    Icon: AlertTriangle,
  },
  high: {
    classes: 'border-orange-500/30 bg-orange-500/10 text-orange-300',
    label: 'High Risk',
    Icon: ShieldAlert,
  },
  critical: {
    classes: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    label: 'Critical',
    Icon: ShieldAlert,
  },
};

export function RiskBadge({ level }: { level: RiskLevel }) {
  const { classes, label, Icon } = RISK_STYLES[level];
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium ${classes}`}>
      <Icon className="h-3 w-3" />
      {label}
    </span>
  );
}

const STATUS_STYLES: Record<ApprovalStatus, { classes: string; label: string; Icon: typeof Clock }> = {
  pending: {
    classes: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
    label: 'Pending',
    Icon: Clock,
  },
  approved: {
    classes: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
    label: 'Approved',
    Icon: CheckCircle2,
  },
  rejected: {
    classes: 'border-rose-500/30 bg-rose-500/10 text-rose-300',
    label: 'Rejected',
    Icon: XCircle,
  },
  edited: {
    classes: 'border-indigo-500/30 bg-indigo-500/15 text-indigo-300',
    label: 'Edited',
    Icon: Edit3,
  },
};

export function StatusBadge({ status }: { status: ApprovalStatus }) {
  const { classes, label, Icon } = STATUS_STYLES[status];
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium ${classes}`}>
      <Icon className="h-3 w-3" />
      {label}
    </span>
  );
}
