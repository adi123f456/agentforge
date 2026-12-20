/**
 * Automations & Leads Control Plane page.
 * Provides a workflow builder/list with the pre-built **Lead Research & HITL
 * Outreach** template button, trigger badges (`webhook`/`cron`/`email`/`form`),
 * visual `trigger -> agent -> actions` DAG step flow viewer, manual test run
 * modal with idempotency key, run history drawer, and the Leads Pipeline tab.
 */

import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  History,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Users,
  Workflow,
} from 'lucide-react';
import { api } from '../lib/api';
import type {
  AutomationCreateRequest,
  AutomationRecord,
  AutomationRunRecord,
  PaginatedResponse,
} from '../types/api';
import { AutomationBuilderForm } from '../components/automations/AutomationBuilderForm';
import { LeadsPipelineTab } from '../components/automations/LeadsPipelineTab';
import { RunHistoryDrawer } from '../components/automations/RunHistoryDrawer';
import { TriggerBadge, resolveTriggerKind } from '../components/automations/TriggerBadge';
import { TriggerTestModal } from '../components/automations/TriggerTestModal';
import { WorkflowFlowViewer } from '../components/automations/WorkflowFlowViewer';

type ActiveTab = 'workflows' | 'leads';

export function AutomationsPage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('workflows');
  const [automations, setAutomations] = useState<AutomationRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [creatingTemplate, setCreatingTemplate] = useState(false);

  const [showBuilder, setShowBuilder] = useState(false);
  const [historyTarget, setHistoryTarget] = useState<AutomationRecord | null>(null);
  const [triggerTarget, setTriggerTarget] = useState<AutomationRecord | null>(null);
  const [runRefreshToken, setRunRefreshToken] = useState(0);
  const [leadsRefreshToken, setLeadsRefreshToken] = useState(0);
  const [lastRunStatuses, setLastRunStatuses] = useState<Record<string, Record<string, string>>>({});

  const fetchAutomations = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.get<PaginatedResponse<AutomationRecord>>(
        '/api/automations?limit=100&offset=0',
      );
      setAutomations(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load automations.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchAutomations();
  }, [fetchAutomations]);

  const handleInstallLeadTemplate = async () => {
    setCreatingTemplate(true);
    setError(null);
    try {
      const template = await api.get<AutomationCreateRequest>(
        '/api/automations/templates/lead-qualification',
      );
      const created = await api.post<AutomationRecord>('/api/automations', template);
      setAutomations((prev) => [created, ...prev]);
      setActiveTab('workflows');
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Failed to create Lead Research template workflow.',
      );
    } finally {
      setCreatingTemplate(false);
    }
  };

  const handleDelete = async (automation: AutomationRecord) => {
    setError(null);
    try {
      await api.delete(`/api/automations/${automation.id}`);
      setAutomations((prev) => prev.filter((item) => item.id !== automation.id));
      if (historyTarget?.id === automation.id) setHistoryTarget(null);
      if (triggerTarget?.id === automation.id) setTriggerTarget(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete automation.');
    }
  };

  const handleRunCompleted = (run: AutomationRunRecord) => {
    const statusMap: Record<string, string> = {};
    for (const out of run.step_outputs) {
      if (typeof out.step_id === 'string' && typeof out.status === 'string') {
        statusMap[out.step_id] = out.status;
      }
    }
    setLastRunStatuses((prev) => ({ ...prev, [run.automation_id]: statusMap }));
    setRunRefreshToken((n) => n + 1);
    setLeadsRefreshToken((n) => n + 1);
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 md:flex-row md:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
            Automations &amp; Leads
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-zinc-400">
            Declarative trigger → agent → actions workflows with idempotency keys, exponential
            retry tracking, HMAC-SHA256 webhooks, and AI-scored lead qualification.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={creatingTemplate}
            onClick={() => void handleInstallLeadTemplate()}
            className="forge-btn-ghost text-xs"
          >
            {creatingTemplate ? (
              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Sparkles className="h-3.5 w-3.5 text-accent" />
            )}
            Lead Research &amp; HITL Outreach
          </button>

          <button
            type="button"
            onClick={() => setShowBuilder(true)}
            className="forge-btn-primary text-xs"
          >
            <Plus className="h-3.5 w-3.5" />
            New Workflow
          </button>
        </div>
      </header>

      {/* Tabs */}
      <div className="flex items-center gap-2 border-b border-zinc-800/80">
        <button
          type="button"
          onClick={() => setActiveTab('workflows')}
          className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
            activeTab === 'workflows'
              ? 'border-accent text-zinc-50'
              : 'border-transparent text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <Workflow className="h-4 w-4" />
          Workflows
          <span className="rounded-full bg-surface-850 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
            {automations.length}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('leads')}
          className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
            activeTab === 'leads'
              ? 'border-accent text-zinc-50'
              : 'border-transparent text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <Users className="h-4 w-4" />
          Leads Pipeline
        </button>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {error}
        </div>
      )}

      {activeTab === 'workflows' ? (
        loading ? (
          <div className="flex items-center justify-center py-16 text-sm text-zinc-400">
            <RefreshCw className="mr-2 h-4 w-4 animate-spin" />
            Loading automations...
          </div>
        ) : automations.length === 0 ? (
          <div className="forge-card py-16 text-center">
            <Workflow className="mx-auto h-9 w-9 text-zinc-600" />
            <h2 className="mt-4 text-base font-semibold text-zinc-100">
              No automation workflows yet
            </h2>
            <p className="mx-auto mt-1.5 max-w-md text-xs text-zinc-400">
              Start instantly with the built-in Lead Research &amp; HITL Outreach template or
              compose your own trigger → agent → actions pipeline.
            </p>
            <div className="mt-6 flex flex-wrap justify-center gap-2.5">
              <button
                type="button"
                disabled={creatingTemplate}
                onClick={() => void handleInstallLeadTemplate()}
                className="forge-btn-primary text-xs"
              >
                <Sparkles className="h-3.5 w-3.5" />
                Lead Research &amp; HITL Outreach
              </button>
              <button
                type="button"
                onClick={() => setShowBuilder(true)}
                className="forge-btn-ghost text-xs"
              >
                <Plus className="h-3.5 w-3.5" />
                Build Custom Workflow
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {automations.map((automation) => {
              const triggerKind = resolveTriggerKind(automation);
              const hasSecret = Boolean(automation.trigger_config?.has_webhook_secret);
              const cronExpr =
                typeof automation.trigger_config?.cron === 'string'
                  ? automation.trigger_config.cron
                  : null;
              const nextRunAt =
                typeof automation.trigger_config?.next_run_at === 'string'
                  ? automation.trigger_config.next_run_at
                  : null;

              return (
                <article key={automation.id} className="forge-card p-5 space-y-4">
                  <div className="flex flex-col justify-between gap-3 lg:flex-row lg:items-start">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-base font-semibold text-zinc-100">
                          {automation.name}
                        </h2>
                        <TriggerBadge kind={triggerKind} />
                        {hasSecret && (
                          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                            <ShieldCheck className="h-3 w-3" />
                            HMAC signed
                          </span>
                        )}
                        <span
                          className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                            automation.is_active
                              ? 'border-zinc-700 bg-surface-850 text-zinc-300'
                              : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                          }`}
                        >
                          {automation.is_active ? 'active' : 'paused'}
                        </span>
                      </div>
                      {automation.description && (
                        <p className="max-w-3xl text-xs leading-relaxed text-zinc-400">
                          {automation.description}
                        </p>
                      )}
                      {cronExpr && (
                        <p className="font-mono text-[11px] text-amber-300/80">
                          schedule: {cronExpr}
                          {nextRunAt ? ` · next UTC: ${nextRunAt.replace('T', ' ').slice(0, 16)}` : ''}
                        </p>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => setTriggerTarget(automation)}
                        className="forge-btn-primary py-1.5 px-3 text-xs"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Trigger Test Run
                      </button>
                      <button
                        type="button"
                        onClick={() => setHistoryTarget(automation)}
                        className="forge-btn-ghost py-1.5 text-xs"
                      >
                        <History className="h-3.5 w-3.5" />
                        Run History
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDelete(automation)}
                        className="rounded-lg border border-zinc-800 bg-surface-900 p-2 text-zinc-400 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300"
                        aria-label={`Delete ${automation.name}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  <div className="rounded-xl border border-zinc-800/80 bg-surface-950/50 p-3">
                    <WorkflowFlowViewer
                      triggerKind={triggerKind}
                      steps={automation.steps}
                      stepStatuses={lastRunStatuses[automation.id]}
                    />
                  </div>
                </article>
              );
            })}
          </div>
        )
      ) : (
        <LeadsPipelineTab refreshSignal={leadsRefreshToken} />
      )}

      {showBuilder && (
        <AutomationBuilderForm
          onClose={() => setShowBuilder(false)}
          onCreated={(created) => {
            setAutomations((prev) => [created, ...prev]);
            setShowBuilder(false);
            setActiveTab('workflows');
          }}
        />
      )}

      <TriggerTestModal
        automation={triggerTarget}
        onClose={() => setTriggerTarget(null)}
        onRunCompleted={handleRunCompleted}
      />

      <RunHistoryDrawer
        automation={historyTarget}
        refreshToken={runRefreshToken}
        onClose={() => setHistoryTarget(null)}
      />
    </div>
  );
}

export default AutomationsPage;
