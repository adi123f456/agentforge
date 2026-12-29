/**
 * Automated Evaluations dashboard page supporting dataset selection,
 * critique-revise toggling, KPI metrics, regression alert banners, SVG trend
 * charts, historical run switching, and an expandable case results drawer.
 */

import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  FlaskConical,
  Loader2,
  Play,
  Sparkles,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import { api } from '../lib/api';
import type {
  EvalCaseResult,
  EvalDataset,
  EvalRunResponse,
  EvalTrendPoint,
  ModelTier,
  PaginatedResponse,
} from '../types/api';
import { CaseResultDrawer, type CaseRefinementDetail } from '../components/evals/CaseResultDrawer';
import { EvalTrendsChart } from '../components/evals/EvalTrendsChart';
import { EmptyState, LoadingState, StatusBanner } from '../components/StatusBanner';

function pct(value: number | undefined | null): string {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(1)}%`;
}

function getSummary<T>(run: EvalRunResponse | null, key: string): T | undefined {
  if (!run?.summary) return undefined;
  return run.summary[key] as T | undefined;
}

export function EvalsPage() {
  const [datasets, setDatasets] = useState<EvalDataset[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [modelTier, setModelTier] = useState<ModelTier>('small');
  const [passThreshold, setPassThreshold] = useState<number>(0.7);
  const [useRefiner, setUseRefiner] = useState<boolean>(false);

  const [runs, setRuns] = useState<EvalRunResponse[]>([]);
  const [activeRun, setActiveRun] = useState<EvalRunResponse | null>(null);
  const [trends, setTrends] = useState<EvalTrendPoint[]>([]);
  const [selectedCase, setSelectedCase] = useState<EvalCaseResult | null>(null);

  const [loadingInit, setLoadingInit] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<unknown>(null);

  const loadHistory = useCallback(async (datasetName?: string) => {
    const query = datasetName ? `?dataset_name=${encodeURIComponent(datasetName)}` : '';
    const [runsRes, trendsRes] = await Promise.all([
      api.get<PaginatedResponse<EvalRunResponse>>(`/api/evals/runs${query}`),
      api.get<EvalTrendPoint[]>(`/api/evals/trends${query}`),
    ]);
    setRuns(runsRes.items);
    setTrends(trendsRes);
    setActiveRun((prev) => {
      if (prev && runsRes.items.some((r) => r.id === prev.id)) return prev;
      return runsRes.items[0] ?? null;
    });
  }, []);

  useEffect(() => {
    let active = true;
    setLoadingInit(true);
    api
      .get<EvalDataset[]>('/api/evals/datasets')
      .then((list) => {
        if (!active) return;
        setDatasets(list);
        const first = list[0]?.name ?? '';
        setSelectedDataset(first);
        return first ? loadHistory(first) : undefined;
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err);
      })
      .finally(() => {
        if (active) setLoadingInit(false);
      });
    return () => {
      active = false;
    };
  }, [loadHistory]);

  const handleDatasetChange = async (name: string) => {
    setSelectedDataset(name);
    setSelectedCase(null);
    setActiveRun(null);
    setError(null);
    try {
      await loadHistory(name);
    } catch (err: unknown) {
      setError(err);
    }
  };

  const handleRunEval = async () => {
    if (!selectedDataset) return;
    setRunning(true);
    setError(null);
    try {
      const created = await api.post<EvalRunResponse>('/api/evals/run', {
        dataset_name: selectedDataset,
        model_tier: modelTier,
        pass_threshold: passThreshold,
        use_refiner: useRefiner,
      });
      setActiveRun(created);
      await loadHistory(selectedDataset);
    } catch (err: unknown) {
      setError(err);
    } finally {
      setRunning(false);
    }
  };

  const handleSelectRunById = async (runId: string) => {
    const existing = runs.find((r) => r.id === runId);
    if (existing) {
      setActiveRun(existing);
      return;
    }
    try {
      const fetched = await api.get<EvalRunResponse>(`/api/evals/runs/${runId}`);
      setActiveRun(fetched);
    } catch (err: unknown) {
      setError(err);
    }
  };

  const currentDataset = datasets.find((d) => d.name === selectedDataset);
  const regressionDetected = Boolean(getSummary<boolean>(activeRun, 'regression_detected'));
  const regressionDelta = getSummary<number | null>(activeRun, 'regression_delta') ?? null;
  const previousOverall = getSummary<number | null>(activeRun, 'previous_overall') ?? null;
  const meanCompleteness = getSummary<number>(activeRun, 'mean_completeness');
  const scoringMode = getSummary<string>(activeRun, 'scoring_mode');
  const passRate = getSummary<number>(activeRun, 'pass_rate');
  const passedCount = getSummary<number>(activeRun, 'passed_count') ?? 0;
  const meanScoreDelta = getSummary<number>(activeRun, 'mean_score_delta') ?? 0;
  const refinerEnabled = Boolean(getSummary<boolean>(activeRun, 'refiner_enabled'));
  const caseDetails =
    getSummary<Record<string, CaseRefinementDetail>>(activeRun, 'case_details') ?? {};

  return (
    <div className="space-y-6">
      <header className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 md:flex-row md:items-end">
        <div>
          <div className="flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-accent" />
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-50">
              Automated Evaluations
            </h1>
          </div>
          <p className="mt-1.5 text-sm text-zinc-400">
            Score datasets with LLM-as-judge rubrics, compare Generate → Critique → Revise
            improvements, and monitor score regressions across runs.
          </p>
        </div>

        {scoringMode && (
          <span className="forge-badge font-mono text-[11px]">
            Judge: {scoringMode}
          </span>
        )}
      </header>

      {/* Run Controls */}
      <section className="forge-card p-5">
        <div className="grid gap-4 lg:grid-cols-12 lg:items-end">
          <div className="space-y-1.5 lg:col-span-4">
            <label htmlFor="eval-dataset" className="text-xs font-medium text-zinc-400">
              Dataset
            </label>
            <select
              id="eval-dataset"
              value={selectedDataset}
              onChange={(e) => void handleDatasetChange(e.target.value)}
              disabled={loadingInit || running || datasets.length === 0}
              className="forge-input"
            >
              {datasets.map((ds) => (
                <option key={ds.name} value={ds.name}>
                  {ds.name} ({ds.cases.length} cases)
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5 lg:col-span-2">
            <label htmlFor="eval-tier" className="text-xs font-medium text-zinc-400">
              Model Tier
            </label>
            <select
              id="eval-tier"
              value={modelTier}
              onChange={(e) => setModelTier(e.target.value as ModelTier)}
              disabled={running}
              className="forge-input"
            >
              <option value="small">small (Groq)</option>
              <option value="mid">mid (NIM)</option>
              <option value="large">large (Claude)</option>
            </select>
          </div>

          <div className="space-y-1.5 lg:col-span-2">
            <label htmlFor="eval-threshold" className="text-xs font-medium text-zinc-400">
              Pass Threshold ({Math.round(passThreshold * 100)}%)
            </label>
            <input
              id="eval-threshold"
              type="range"
              min={0.3}
              max={0.95}
              step={0.05}
              value={passThreshold}
              onChange={(e) => setPassThreshold(Number(e.target.value))}
              className="w-full accent-indigo-500"
            />
          </div>

          <div className="flex items-center lg:col-span-2">
            <button
              type="button"
              role="switch"
              aria-checked={useRefiner}
              onClick={() => setUseRefiner((v) => !v)}
              className={`flex w-full items-center justify-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition ${
                useRefiner
                  ? 'border-accent/60 bg-accent/15 text-indigo-200'
                  : 'border-zinc-800 bg-surface-950 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Critique–Revise
            </button>
          </div>

          <div className="lg:col-span-2">
            <button
              type="button"
              onClick={() => void handleRunEval()}
              disabled={!selectedDataset || running || loadingInit}
              className="forge-btn-primary w-full"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Run Eval
                </>
              )}
            </button>
          </div>
        </div>

        {currentDataset && (
          <p className="mt-3 border-t border-zinc-800/70 pt-3 text-xs text-zinc-500">
            {currentDataset.description}
          </p>
        )}
      </section>

      {error !== null && (
        <StatusBanner
          error={error}
          onRetry={() => void (selectedDataset ? loadHistory(selectedDataset) : undefined)}
        />
      )}

      {loadingInit && datasets.length === 0 ? (
        <LoadingState label="Loading evaluation datasets and run history..." />
      ) : null}

      {/* Regression Alert Banner */}
      {regressionDetected && (
        <div
          role="alert"
          className="flex flex-col gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div>
              <p className="text-sm font-semibold text-amber-200">Regression Detected</p>
              <p className="text-xs text-amber-200/80">
                Overall score dropped by{' '}
                <span className="font-mono font-semibold">
                  {regressionDelta !== null ? `${Math.abs(regressionDelta * 100).toFixed(1)}%` : '—'}
                </span>{' '}
                compared to the previous run ({pct(previousOverall)} → {pct(activeRun?.scores.overall)}).
              </p>
            </div>
          </div>
          <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-amber-200">
            Dataset: {activeRun?.dataset_name}
          </span>
        </div>
      )}

      {/* KPI Cards */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="forge-card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">Correctness</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-emerald-300">
            {pct(activeRun?.scores.correctness)}
          </p>
          <p className="mt-1 text-xs text-zinc-500">Factual match vs expected answer</p>
        </div>

        <div className="forge-card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">Groundedness</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-amber-300">
            {pct(activeRun?.scores.groundedness)}
          </p>
          <p className="mt-1 text-xs text-zinc-500">Support inside reference context</p>
        </div>

        <div className="forge-card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">Relevance</p>
          <p className="mt-2 font-mono text-2xl font-semibold text-sky-300">
            {pct(activeRun?.scores.relevance)}
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            {typeof meanCompleteness === 'number'
              ? `Completeness: ${pct(meanCompleteness)}`
              : 'Alignment with prompt intent'}
          </p>
        </div>

        <div className="forge-card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">Overall</p>
          <div className="mt-2 flex items-baseline gap-2">
            <p className="font-mono text-2xl font-semibold text-indigo-300">
              {pct(activeRun?.scores.overall)}
            </p>
            {refinerEnabled && (
              <span className="font-mono text-xs text-emerald-400">
                Δ {meanScoreDelta >= 0 ? '+' : ''}
                {(meanScoreDelta * 100).toFixed(1)}%
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-zinc-500">
            {activeRun
              ? `${passedCount}/${activeRun.case_count} passed (${pct(passRate)})`
              : 'Weighted rubric score'}
          </p>
        </div>
      </section>

      {/* Trend Chart + Recent Runs */}
      <section className="grid gap-4 xl:grid-cols-3">
        <div className="forge-card p-5 xl:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-accent" />
              <h2 className="text-sm font-semibold text-zinc-100">Score Trends</h2>
            </div>
            <span className="font-mono text-[11px] text-zinc-500">
              {trends.length} run{trends.length === 1 ? '' : 's'}
            </span>
          </div>
          <EvalTrendsChart
            points={trends}
            selectedRunId={activeRun?.id}
            onSelectRun={(id) => void handleSelectRunById(id)}
          />
        </div>

        <div className="forge-card flex flex-col p-5">
          <h2 className="mb-3 text-sm font-semibold text-zinc-100">Recent Runs</h2>
          {runs.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-lg border border-dashed border-zinc-800 p-4 text-xs text-zinc-500">
              No runs recorded yet.
            </div>
          ) : (
            <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
              {runs.map((run) => {
                const isActive = activeRun?.id === run.id;
                const isReg = Boolean(run.summary?.regression_detected);
                const isRef = Boolean(run.summary?.refiner_enabled);
                return (
                  <button
                    key={run.id}
                    type="button"
                    onClick={() => setActiveRun(run)}
                    className={`w-full rounded-lg border px-3 py-2.5 text-left transition ${
                      isActive
                        ? 'border-accent/50 bg-accent/10'
                        : 'border-zinc-800/80 bg-surface-950/60 hover:border-zinc-700'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-medium text-zinc-200">
                        {run.id.slice(0, 8)}
                      </span>
                      <span className="font-mono text-xs font-semibold text-indigo-300">
                        {pct(run.scores.overall)}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-zinc-500">
                      <span className="rounded bg-surface-800 px-1.5 py-0.5 font-mono">
                        {run.model_tier}
                      </span>
                      {isRef && (
                        <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-indigo-300">
                          refined
                        </span>
                      )}
                      {isReg && (
                        <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">
                          regression
                        </span>
                      )}
                      <span className="ml-auto">
                        {new Date(run.created_at).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Per-case results table */}
      <section className="forge-card overflow-hidden">
        <div className="flex items-center justify-between border-b border-zinc-800/80 px-5 py-4">
          <h2 className="text-sm font-semibold text-zinc-100">Case Results</h2>
          <span className="text-xs text-zinc-500">
            Click any case to inspect rationale & critique-revise diff
          </span>
        </div>

        {!activeRun || activeRun.results.length === 0 ? (
          <EmptyState
            icon={FlaskConical}
            title="No evaluation results yet"
            description="Select a dataset above and click Run Eval to view case-by-case rubric scores."
            className="border-0 bg-transparent shadow-none"
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-sm">
              <thead className="border-b border-zinc-800/80 bg-surface-950/60 text-xs uppercase tracking-wider text-zinc-500">
                <tr>
                  <th className="px-5 py-3 font-medium">Case</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Correctness</th>
                  <th className="px-4 py-3 font-medium">Groundedness</th>
                  <th className="px-4 py-3 font-medium">Relevance</th>
                  <th className="px-4 py-3 font-medium">Overall</th>
                  <th className="px-4 py-3 text-right font-medium">Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60">
                {activeRun.results.map((item) => {
                  const detail = caseDetails[item.case_id];
                  const delta = typeof detail?.score_delta === 'number' ? detail.score_delta : null;
                  return (
                    <tr
                      key={item.case_id}
                      onClick={() => setSelectedCase(item)}
                      className="cursor-pointer transition hover:bg-surface-850/80"
                    >
                      <td className="px-5 py-3">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs font-medium text-zinc-200">
                            {item.case_id}
                          </span>
                          {detail?.difficulty && (
                            <span className="rounded bg-surface-800 px-1.5 py-0.5 text-[10px] capitalize text-zinc-400">
                              {detail.difficulty}
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 line-clamp-1 max-w-md text-xs text-zinc-400">
                          {item.input}
                        </p>
                      </td>
                      <td className="px-4 py-3">
                        {item.passed ? (
                          <span className="inline-flex items-center gap-1 text-xs text-emerald-300">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Pass
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-xs text-rose-300">
                            <XCircle className="h-3.5 w-3.5" /> Fail
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-zinc-300">
                        {pct(item.scores.correctness)}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-zinc-300">
                        {pct(item.scores.groundedness)}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-zinc-300">
                        {pct(item.scores.relevance)}
                      </td>
                      <td className="px-4 py-3">
                        <span className="font-mono text-xs font-semibold text-indigo-300">
                          {pct(item.scores.overall)}
                        </span>
                        {delta !== null && detail?.refiner_applied && (
                          <span
                            className={`ml-1.5 font-mono text-[10px] ${
                              delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                            }`}
                          >
                            {delta >= 0 ? '+' : ''}
                            {(delta * 100).toFixed(0)}%
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <ChevronRight className="ml-auto h-4 w-4 text-zinc-500" />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <CaseResultDrawer
        result={selectedCase}
        detail={selectedCase ? caseDetails[selectedCase.case_id] : undefined}
        onClose={() => setSelectedCase(null)}
      />
    </div>
  );
}
