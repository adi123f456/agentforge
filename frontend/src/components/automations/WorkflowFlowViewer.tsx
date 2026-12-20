/**
 * Visual `trigger -> agent -> actions` workflow DAG step viewer matching
 * AgentForge's dark Tailwind aesthetic.
 */

import {
  ArrowRight,
  Bell,
  Bot,
  CheckCircle2,
  Database,
  Globe,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Wrench,
  XCircle,
} from 'lucide-react';
import type { WorkflowStep } from '../../types/api';
import { TriggerBadge, type DisplayTriggerKind } from './TriggerBadge';

interface WorkflowFlowViewerProps {
  triggerKind: DisplayTriggerKind;
  steps: WorkflowStep[];
  compact?: boolean;
  stepStatuses?: Record<string, string>;
}

function getNodeRole(step: WorkflowStep): 'agent' | 'action' {
  const configured = step.config?.role;
  if (configured === 'agent' || configured === 'action') return configured;
  if (step.action_type === 'llm' || step.action_type === 'score_lead') return 'agent';
  if (step.config?.task === 'research_company') return 'agent';
  return 'action';
}

function getStepIcon(step: WorkflowStep) {
  const task = step.config?.task;
  if (task === 'research_company') return Bot;
  if (task === 'save_lead') return Database;
  if (task === 'draft_outreach_hitl') return ShieldAlert;
  switch (step.action_type) {
    case 'llm':
      return Sparkles;
    case 'score_lead':
      return Bot;
    case 'webhook_call':
      return Globe;
    case 'notify':
      return Bell;
    default:
      return Wrench;
  }
}

export function WorkflowFlowViewer({
  triggerKind,
  steps,
  compact = false,
  stepStatuses,
}: WorkflowFlowViewerProps) {
  return (
    <div className="overflow-x-auto pb-1">
      <div className="flex min-w-max items-stretch gap-2">
        {/* Trigger node */}
        <div
          className={`flex flex-col justify-between rounded-lg border border-zinc-700/80 bg-surface-950/90 ${
            compact ? 'px-3 py-2 min-w-[120px]' : 'px-3.5 py-2.5 min-w-[140px]'
          }`}
        >
          <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
            Trigger
          </span>
          <div className="mt-1.5">
            <TriggerBadge kind={triggerKind} />
          </div>
        </div>

        {steps.length > 0 && (
          <div className="flex items-center text-zinc-600">
            <ArrowRight className="h-4 w-4 shrink-0" />
          </div>
        )}

        {steps.map((step, index) => {
          const role = getNodeRole(step);
          const Icon = getStepIcon(step);
          const status = stepStatuses?.[step.id];
          const isAgent = role === 'agent';

          const borderClass =
            status === 'succeeded'
              ? 'border-emerald-500/40 bg-emerald-500/5'
              : status === 'failed'
                ? 'border-rose-500/40 bg-rose-500/5'
                : isAgent
                  ? 'border-accent/40 bg-accent/5'
                  : 'border-zinc-800 bg-surface-850/90';

          return (
            <div key={step.id} className="flex items-stretch gap-2">
              <div
                className={`flex flex-col justify-between rounded-lg border ${borderClass} ${
                  compact ? 'px-3 py-2 min-w-[155px] max-w-[190px]' : 'px-3.5 py-2.5 min-w-[175px] max-w-[220px]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`font-mono text-[10px] uppercase tracking-wider ${
                      isAgent ? 'text-accent-hover' : 'text-zinc-500'
                    }`}
                  >
                    {role}
                  </span>
                  <div className="flex items-center gap-1">
                    {step.max_retries > 0 && (
                      <span
                        title={`Max retries: ${step.max_retries}`}
                        className="inline-flex items-center gap-0.5 font-mono text-[10px] text-zinc-500"
                      >
                        <RefreshCw className="h-2.5 w-2.5" />
                        {step.max_retries}
                      </span>
                    )}
                    {status === 'succeeded' && (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    )}
                    {status === 'failed' && <XCircle className="h-3.5 w-3.5 text-rose-400" />}
                  </div>
                </div>

                <div className="mt-1.5 flex items-center gap-1.5">
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 ${
                      isAgent ? 'text-accent-hover' : 'text-zinc-400'
                    }`}
                  />
                  <span className="truncate text-xs font-medium text-zinc-100">{step.name}</span>
                </div>

                {!compact && (
                  <span className="mt-1 font-mono text-[10px] text-zinc-500">
                    {step.action_type}
                    {step.config?.task ? ` · ${String(step.config.task)}` : ''}
                  </span>
                )}
              </div>

              {index < steps.length - 1 && (
                <div className="flex items-center text-zinc-600">
                  <ArrowRight className="h-4 w-4 shrink-0" />
                </div>
              )}
            </div>
          );
        })}

        {steps.length === 0 && (
          <div className="flex items-center rounded-lg border border-dashed border-zinc-800 px-3 py-2 text-xs text-zinc-500">
            No steps configured
          </div>
        )}
      </div>
    </div>
  );
}
