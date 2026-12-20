/**
 * Expandable Thought / Action / Observation step timeline for a ReAct agent run.
 */

import { useState } from 'react';
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Eye,
  Loader2,
  PauseCircle,
} from 'lucide-react';
import type { AgentStep } from '../../types/api';
import { ToolCallCard } from './ToolCallCard';

interface StepTimelineProps {
  steps: AgentStep[];
  isStreaming?: boolean;
  defaultOpen?: boolean;
}

export function StepTimeline({ steps, isStreaming = false, defaultOpen = false }: StepTimelineProps) {
  const [open, setOpen] = useState(defaultOpen || isStreaming);

  if (steps.length === 0 && !isStreaming) {
    return null;
  }

  return (
    <div className="rounded-lg border border-zinc-800/80 bg-surface-900/70">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-zinc-300 transition hover:bg-surface-850/70"
      >
        <div className="flex items-center gap-2">
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-zinc-400" />
          )}
          <Brain className="h-3.5 w-3.5 text-accent" />
          <span>
            Reasoning trace ({steps.length} {steps.length === 1 ? 'step' : 'steps'})
          </span>
        </div>

        {isStreaming && (
          <span className="inline-flex items-center gap-1.5 text-[11px] text-accent-hover">
            <Loader2 className="h-3 w-3 animate-spin" />
            Thinking...
          </span>
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-zinc-800/80 p-3">
          {steps.map((step) => {
            const isPaused = Boolean(step.tool_call?.requires_approval && step.tool_call?.approval_id && step.tool_call.output === undefined && !step.tool_call.error);
            return (
              <div
                key={`${step.step_index}-${step.is_final ? 'final' : 'act'}`}
                className="relative pl-5"
              >
                <div className="absolute left-1.5 top-5 bottom-0 w-px bg-zinc-800 last:hidden" />
                <div
                  className={`absolute left-0 top-1 flex h-3.5 w-3.5 items-center justify-center rounded-full ${
                    step.is_final
                      ? 'bg-emerald-500/20 text-emerald-400'
                      : isPaused
                        ? 'bg-amber-500/20 text-amber-400'
                        : 'bg-accent/20 text-accent-hover'
                  }`}
                >
                  {step.is_final ? (
                    <CheckCircle2 className="h-2.5 w-2.5" />
                  ) : isPaused ? (
                    <PauseCircle className="h-2.5 w-2.5" />
                  ) : (
                    <span className="h-1.5 w-1.5 rounded-full bg-current" />
                  )}
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center gap-2 text-[11px]">
                    <span className="font-mono font-semibold text-zinc-400">
                      Step {step.step_index + 1}
                    </span>
                    <span className="text-zinc-500">
                      {step.is_final ? 'Final Synthesis' : isPaused ? 'HITL Pause' : 'Thought & Action'}
                    </span>
                  </div>

                  <p className="text-xs leading-relaxed text-zinc-300">{step.thought}</p>

                  {step.tool_call && (
                    <div className="pt-1">
                      <ToolCallCard
                        call={step.tool_call}
                        defaultExpanded={Boolean(step.tool_call.error) || isPaused}
                      />
                    </div>
                  )}

                  {step.observation && !step.tool_call && (
                    <div className="flex items-start gap-1.5 rounded-md border border-zinc-800 bg-surface-950/70 p-2 text-[11px] text-zinc-400">
                      <Eye className="mt-0.5 h-3 w-3 shrink-0 text-zinc-500" />
                      <span className="break-words">{step.observation}</span>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
