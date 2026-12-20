/**
 * Declarative automation builder drawer allowing users to configure trigger type
 * (`webhook` / `cron` / `email` / `form`), live cron schedule validation,
 * webhook HMAC secret, and composable `trigger -> agent -> actions` steps.
 */

import { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Plus,
  RefreshCw,
  Shield,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../../lib/api';
import type {
  AutomationCreateRequest,
  AutomationRecord,
  TriggerType,
  WorkflowStep,
} from '../../types/api';
import { WorkflowFlowViewer } from './WorkflowFlowViewer';
import type { DisplayTriggerKind } from './TriggerBadge';

interface CronValidationResponse {
  valid: boolean;
  expression: string;
  description?: string | null;
  next_runs: string[];
  error?: string | null;
}

interface AutomationBuilderFormProps {
  onClose: () => void;
  onCreated: (automation: AutomationRecord) => void;
}

const TRIGGER_OPTIONS: Array<{
  kind: 'webhook' | 'cron' | 'email' | 'form';
  canonical: TriggerType;
  label: string;
  hint: string;
}> = [
  { kind: 'webhook', canonical: 'webhook', label: 'Webhook', hint: 'HMAC-SHA256 signed POST' },
  { kind: 'cron', canonical: 'schedule', label: 'Cron', hint: 'Recurring UTC schedule' },
  { kind: 'email', canonical: 'event', label: 'Email', hint: 'Inbound message event' },
  { kind: 'form', canonical: 'webhook', label: 'Form', hint: 'Lead capture submission' },
];

const ACTION_TYPES: WorkflowStep['action_type'][] = [
  'tool',
  'llm',
  'score_lead',
  'webhook_call',
  'notify',
];

function makeEmptyStep(index: number): WorkflowStep {
  return {
    id: `step_${Date.now()}_${index}`,
    name: index === 0 ? 'Analyze Input' : `Action Step ${index + 1}`,
    action_type: index === 0 ? 'llm' : 'notify',
    config: index === 0 ? { role: 'agent' } : { role: 'action', channel: 'in_app' },
    max_retries: 2,
  };
}

export function AutomationBuilderForm({ onClose, onCreated }: AutomationBuilderFormProps) {
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [triggerKind, setTriggerKind] = useState<'webhook' | 'cron' | 'email' | 'form'>('webhook');
  const [cronExpression, setCronExpression] = useState('0 9 * * MON-FRI');
  const [cronCheck, setCronCheck] = useState<CronValidationResponse | null>(null);
  const [webhookSecret, setWebhookSecret] = useState('');
  const [steps, setSteps] = useState<WorkflowStep[]>([makeEmptyStep(0), makeEmptyStep(1)]);
  const [samplePayload, setSamplePayload] = useState<Record<string, unknown> | undefined>();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedMeta =
    TRIGGER_OPTIONS.find((opt) => opt.kind === triggerKind) ?? TRIGGER_OPTIONS[0];

  const handleLoadLeadTemplate = async () => {
    setError(null);
    try {
      const template = await api.get<AutomationCreateRequest>(
        '/api/automations/templates/lead-qualification',
      );
      setName(template.name);
      setDescription(template.description ?? '');
      const kind = template.trigger_config?.trigger_kind;
      if (kind === 'webhook' || kind === 'cron' || kind === 'email' || kind === 'form') {
        setTriggerKind(kind);
      } else {
        setTriggerKind('form');
      }
      setSteps(template.steps ?? []);
      setSamplePayload(
        template.trigger_config?.sample_payload as Record<string, unknown> | undefined,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load template.');
    }
  };

  const handleValidateCron = async () => {
    setError(null);
    try {
      const res = await api.post<CronValidationResponse>('/api/automations/cron/validate', {
        expression: cronExpression,
        count: 3,
      });
      setCronCheck(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to validate cron expression.');
    }
  };

  const updateStep = (idx: number, patch: Partial<WorkflowStep>) => {
    setSteps((prev) => prev.map((step, i) => (i === idx ? { ...step, ...patch } : step)));
  };

  const handleAddStep = () => {
    setSteps((prev) => [...prev, makeEmptyStep(prev.length)]);
  };

  const handleRemoveStep = (idx: number) => {
    setSteps((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError('Workflow name is required.');
      return;
    }

    const triggerConfig: Record<string, unknown> = { trigger_kind: triggerKind };
    if (triggerKind === 'cron') {
      triggerConfig.cron = cronExpression.trim();
    }
    if (samplePayload) {
      triggerConfig.sample_payload = samplePayload;
    }

    setSubmitting(true);
    setError(null);
    try {
      const created = await api.post<AutomationRecord>('/api/automations', {
        name: name.trim(),
        description: description.trim(),
        trigger_type: selectedMeta.canonical,
        trigger_config: triggerConfig,
        steps,
        is_active: true,
        webhook_secret: webhookSecret.trim() || null,
      });
      onCreated(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create automation.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-zinc-800 bg-surface-900 shadow-2xl">
        <div className="flex items-start justify-between border-b border-zinc-800 px-6 py-4">
          <div>
            <h2 className="text-base font-semibold text-zinc-50">New Automation Workflow</h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Compose a declarative trigger → agent → actions pipeline.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleLoadLeadTemplate}
              className="forge-btn-ghost text-xs"
            >
              <Sparkles className="h-3.5 w-3.5 text-accent" />
              Lead Research Template
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-surface-800 hover:text-zinc-100"
              aria-label="Close builder"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="flex-1 overflow-y-auto p-6 space-y-5">
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Workflow Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Lead Research & HITL Outreach"
                className="forge-input"
              />
            </div>

            <div className="sm:col-span-2">
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Description
              </label>
              <input
                type="text"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Briefly describe what this automation orchestrates"
                className="forge-input"
              />
            </div>
          </div>

          <div>
            <label className="mb-2 block text-xs font-medium text-zinc-300">Trigger Type</label>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {TRIGGER_OPTIONS.map((opt) => {
                const active = triggerKind === opt.kind;
                return (
                  <button
                    key={opt.kind}
                    type="button"
                    onClick={() => {
                      setTriggerKind(opt.kind);
                      setCronCheck(null);
                    }}
                    className={`rounded-lg border p-2.5 text-left transition ${
                      active
                        ? 'border-accent bg-accent/15 text-zinc-50'
                        : 'border-zinc-800 bg-surface-950 text-zinc-400 hover:border-zinc-700'
                    }`}
                  >
                    <p className="text-xs font-semibold">{opt.label}</p>
                    <p className="mt-0.5 text-[10px] text-zinc-500">{opt.hint}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {triggerKind === 'cron' && (
            <div className="rounded-xl border border-zinc-800 bg-surface-950 p-4 space-y-2.5">
              <label className="block text-xs font-medium text-zinc-300">
                Cron Expression (UTC)
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={cronExpression}
                  onChange={(e) => setCronExpression(e.target.value)}
                  placeholder="0 9 * * MON-FRI"
                  className="forge-input font-mono text-xs"
                />
                <button
                  type="button"
                  onClick={handleValidateCron}
                  className="forge-btn-ghost shrink-0 text-xs"
                >
                  Validate
                </button>
              </div>
              {cronCheck && (
                <div
                  className={`rounded-lg border px-3 py-2 text-xs ${
                    cronCheck.valid
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                      : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
                  }`}
                >
                  {cronCheck.valid ? (
                    <div className="space-y-1">
                      <p className="flex items-center gap-1.5 font-medium">
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        {cronCheck.description}
                      </p>
                      <p className="font-mono text-[11px] text-emerald-300/80">
                        Next: {cronCheck.next_runs.map((t) => t.replace('T', ' ').slice(0, 16)).join(' · ')}
                      </p>
                    </div>
                  ) : (
                    <p>{cronCheck.error}</p>
                  )}
                </div>
              )}
            </div>
          )}

          {(triggerKind === 'webhook' || triggerKind === 'form') && (
            <div>
              <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-zinc-300">
                <Shield className="h-3.5 w-3.5 text-accent" />
                Webhook HMAC Secret (optional)
              </label>
              <input
                type="password"
                value={webhookSecret}
                onChange={(e) => setWebhookSecret(e.target.value)}
                placeholder="Stored securely for constant-time X-Webhook-Signature verification"
                className="forge-input font-mono text-xs"
                autoComplete="new-password"
              />
            </div>
          )}

          <div className="space-y-2">
            <p className="text-xs font-medium text-zinc-300">Live Flow Preview</p>
            <div className="rounded-xl border border-zinc-800/80 bg-surface-950/60 p-3">
              <WorkflowFlowViewer
                triggerKind={triggerKind as DisplayTriggerKind}
                steps={steps}
                compact
              />
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-zinc-300">
                Workflow Steps ({steps.length})
              </label>
              <button
                type="button"
                onClick={handleAddStep}
                className="forge-btn-ghost py-1 text-xs"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Step
              </button>
            </div>

            {steps.map((step, idx) => (
              <div
                key={step.id}
                className="grid gap-2.5 rounded-xl border border-zinc-800 bg-surface-950 p-3 sm:grid-cols-12 sm:items-end"
              >
                <div className="sm:col-span-5">
                  <label className="mb-1 block text-[10px] font-mono uppercase text-zinc-500">
                    Step Name
                  </label>
                  <input
                    type="text"
                    value={step.name}
                    onChange={(e) => updateStep(idx, { name: e.target.value })}
                    className="forge-input py-1.5 text-xs"
                  />
                </div>
                <div className="sm:col-span-4">
                  <label className="mb-1 block text-[10px] font-mono uppercase text-zinc-500">
                    Action Type
                  </label>
                  <select
                    value={step.action_type}
                    onChange={(e) =>
                      updateStep(idx, {
                        action_type: e.target.value as WorkflowStep['action_type'],
                      })
                    }
                    className="forge-input py-1.5 text-xs"
                  >
                    {ACTION_TYPES.map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="sm:col-span-2">
                  <label className="mb-1 block text-[10px] font-mono uppercase text-zinc-500">
                    Retries
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={5}
                    value={step.max_retries}
                    onChange={(e) =>
                      updateStep(idx, {
                        max_retries: Math.max(0, Math.min(5, Number(e.target.value) || 0)),
                      })
                    }
                    className="forge-input py-1.5 font-mono text-xs"
                  />
                </div>
                <div className="flex justify-end sm:col-span-1">
                  <button
                    type="button"
                    onClick={() => handleRemoveStep(idx)}
                    className="rounded-lg p-2 text-zinc-500 transition hover:bg-rose-500/10 hover:text-rose-400"
                    aria-label="Remove step"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 border-t border-zinc-800 pt-4">
            <button type="button" onClick={onClose} className="forge-btn-ghost">
              Cancel
            </button>
            <button type="submit" disabled={submitting} className="forge-btn-primary">
              {submitting ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  Creating...
                </>
              ) : (
                'Create Automation'
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
