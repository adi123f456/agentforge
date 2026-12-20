/**
 * Modal form for manually triggering an automation test run with an editable
 * JSON payload and explicit idempotency key.
 */

import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, KeyRound, Play, RefreshCw, X } from 'lucide-react';
import { api } from '../../lib/api';
import type { AutomationRecord, AutomationRunRecord } from '../../types/api';

interface TriggerTestModalProps {
  automation: AutomationRecord | null;
  onClose: () => void;
  onRunCompleted: (run: AutomationRunRecord) => void;
}

function defaultPayloadFor(automation: AutomationRecord): string {
  const sample = automation.trigger_config?.sample_payload;
  if (sample && typeof sample === 'object') {
    return JSON.stringify(sample, null, 2);
  }
  return JSON.stringify(
    {
      event: 'manual.test',
      data: {
        name: 'Maya Patel',
        email: 'maya.patel@northstarcloud.io',
        company: 'Northstar Cloud',
        role: 'VP of Engineering',
        source: 'demo',
        notes: 'Evaluating an enterprise AI workflow pilot for Q2 with SOC2 requirements.',
      },
    },
    null,
    2,
  );
}

export function TriggerTestModal({
  automation,
  onClose,
  onRunCompleted,
}: TriggerTestModalProps) {
  const [idempotencyKey, setIdempotencyKey] = useState('');
  const [payloadText, setPayloadText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AutomationRunRecord | null>(null);

  useEffect(() => {
    if (!automation) return;
    setPayloadText(defaultPayloadFor(automation));
    setIdempotencyKey(`test-${automation.id.slice(0, 6)}-${Date.now()}`);
    setError(null);
    setResult(null);
  }, [automation]);

  if (!automation) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    let parsed: Record<string, unknown>;
    try {
      const candidate = JSON.parse(payloadText) as unknown;
      if (!candidate || typeof candidate !== 'object' || Array.isArray(candidate)) {
        throw new Error('Payload must be a JSON object.');
      }
      parsed = candidate as Record<string, unknown>;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid JSON payload.');
      return;
    }

    const body = {
      event: typeof parsed.event === 'string' ? parsed.event : 'manual.test',
      idempotency_key: idempotencyKey.trim() || null,
      data:
        parsed.data && typeof parsed.data === 'object' && !Array.isArray(parsed.data)
          ? (parsed.data as Record<string, unknown>)
          : parsed,
    };

    setSubmitting(true);
    try {
      const run = await api.post<AutomationRunRecord>(
        `/api/automations/${automation.id}/trigger`,
        body,
      );
      setResult(run);
      onRunCompleted(run);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to trigger automation.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl rounded-xl border border-zinc-800 bg-surface-900 shadow-2xl">
        <div className="flex items-start justify-between border-b border-zinc-800 px-6 py-4">
          <div>
            <h2 className="text-base font-semibold text-zinc-50">Trigger Test Run</h2>
            <p className="mt-0.5 text-xs text-zinc-400">{automation.name}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-surface-800 hover:text-zinc-100"
            aria-label="Close trigger modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-6">
          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-zinc-300">
              <KeyRound className="h-3.5 w-3.5 text-accent" />
              Idempotency Key
            </label>
            <input
              type="text"
              value={idempotencyKey}
              onChange={(e) => setIdempotencyKey(e.target.value)}
              placeholder="e.g. lead-test-001 (re-sending same key deduplicates)"
              className="forge-input font-mono text-xs"
            />
            <p className="mt-1 text-[11px] text-zinc-500">
              Submitting the same idempotency key twice safely returns the original run without re-executing steps.
            </p>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Trigger Payload (JSON)
            </label>
            <textarea
              rows={9}
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
              className="forge-input font-mono text-xs leading-relaxed"
              spellCheck={false}
            />
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {error}
            </div>
          )}

          {result && (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2.5 text-xs text-emerald-200">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  Run <code className="font-mono">{result.id.slice(0, 8)}</code> finished with status{' '}
                  <strong className="font-semibold">{result.status}</strong> ({result.step_outputs.length}{' '}
                  steps, {result.retry_count} retries).
                </span>
              </div>
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-2">
            <button type="button" onClick={onClose} className="forge-btn-ghost">
              Close
            </button>
            <button type="submit" disabled={submitting} className="forge-btn-primary">
              {submitting ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  Executing...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  Run Workflow
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
