/**
 * Visual badge displaying an automation's logical trigger kind
 * (`webhook`, `cron`, `email`, `form`, or canonical `schedule`/`manual`/`event`).
 */

import { Clock, FileInput, Mail, Play, Webhook, Zap, type LucideIcon } from 'lucide-react';
import type { AutomationRecord, TriggerType } from '../../types/api';

export type DisplayTriggerKind =
  | 'webhook'
  | 'cron'
  | 'email'
  | 'form'
  | 'schedule'
  | 'manual'
  | 'event';

interface TriggerMeta {
  label: string;
  icon: LucideIcon;
  className: string;
}

const TRIGGER_META: Record<DisplayTriggerKind, TriggerMeta> = {
  webhook: {
    label: 'webhook',
    icon: Webhook,
    className: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-300',
  },
  cron: {
    label: 'cron',
    icon: Clock,
    className: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
  },
  schedule: {
    label: 'cron',
    icon: Clock,
    className: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
  },
  email: {
    label: 'email',
    icon: Mail,
    className: 'border-sky-500/30 bg-sky-500/10 text-sky-300',
  },
  form: {
    label: 'form',
    icon: FileInput,
    className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  },
  manual: {
    label: 'manual',
    icon: Play,
    className: 'border-zinc-700 bg-zinc-800/80 text-zinc-300',
  },
  event: {
    label: 'event',
    icon: Zap,
    className: 'border-violet-500/30 bg-violet-500/10 text-violet-300',
  },
};

export function resolveTriggerKind(
  automation: Pick<AutomationRecord, 'trigger_type' | 'trigger_config'>,
): DisplayTriggerKind {
  const raw = automation.trigger_config?.trigger_kind;
  if (typeof raw === 'string' && raw in TRIGGER_META) {
    return raw as DisplayTriggerKind;
  }
  return automation.trigger_type as TriggerType;
}

interface TriggerBadgeProps {
  kind: DisplayTriggerKind;
  className?: string;
}

export function TriggerBadge({ kind, className = '' }: TriggerBadgeProps) {
  const meta = TRIGGER_META[kind] ?? TRIGGER_META.webhook;
  const Icon = meta.icon;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium lowercase ${meta.className} ${className}`}
    >
      <Icon className="h-3 w-3" />
      {meta.label}
    </span>
  );
}
