/**
 * Pure SVG trend line chart plotting overall, correctness, and groundedness
 * scores across historical evaluation runs.
 */

import { useState } from 'react';
import type { EvalTrendPoint } from '../../types/api';

interface EvalTrendsChartProps {
  points: EvalTrendPoint[];
  selectedRunId?: string | null;
  onSelectRun?: (runId: string) => void;
}

const CHART_WIDTH = 760;
const CHART_HEIGHT = 240;
const PAD_LEFT = 44;
const PAD_RIGHT = 20;
const PAD_TOP = 18;
const PAD_BOTTOM = 34;

const SERIES = [
  { key: 'overall' as const, label: 'Overall', color: '#818cf8', strokeWidth: 2.5 },
  { key: 'correctness' as const, label: 'Correctness', color: '#34d399', strokeWidth: 1.75 },
  { key: 'groundedness' as const, label: 'Groundedness', color: '#fbbf24', strokeWidth: 1.75 },
];

export function EvalTrendsChart({ points, selectedRunId, onSelectRun }: EvalTrendsChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  if (points.length === 0) {
    return (
      <div className="flex h-56 items-center justify-center rounded-lg border border-dashed border-zinc-800 bg-surface-950/50 text-xs text-zinc-500">
        Run an evaluation to populate score trend history.
      </div>
    );
  }

  const innerW = CHART_WIDTH - PAD_LEFT - PAD_RIGHT;
  const innerH = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;

  const xFor = (idx: number): number => {
    if (points.length === 1) return PAD_LEFT + innerW / 2;
    return PAD_LEFT + (idx / (points.length - 1)) * innerW;
  };
  const yFor = (val: number): number => PAD_TOP + (1 - Math.max(0, Math.min(1, val))) * innerH;

  const buildPath = (key: 'overall' | 'correctness' | 'groundedness'): string =>
    points
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${xFor(idx).toFixed(1)} ${yFor(pt[key]).toFixed(1)}`)
      .join(' ');

  const overallAreaPath =
    points.length > 1
      ? `${buildPath('overall')} L ${xFor(points.length - 1).toFixed(1)} ${(PAD_TOP + innerH).toFixed(1)} L ${xFor(0).toFixed(1)} ${(PAD_TOP + innerH).toFixed(1)} Z`
      : '';

  const hovered = hoveredIdx !== null ? points[hoveredIdx] : null;
  const gridTicks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-4">
          {SERIES.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5 text-xs text-zinc-400">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: s.color }}
              />
              {s.label}
            </span>
          ))}
        </div>
        {hovered && (
          <div className="font-mono text-[11px] text-zinc-300">
            Run {hovered.run_id.slice(0, 8)} ·{' '}
            <span className="text-indigo-300">Overall {(hovered.overall * 100).toFixed(1)}%</span> ·{' '}
            <span className="text-emerald-300">Corr {(hovered.correctness * 100).toFixed(1)}%</span> ·{' '}
            <span className="text-amber-300">Grnd {(hovered.groundedness * 100).toFixed(1)}%</span>
          </div>
        )}
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          className="h-60 w-full min-w-[460px] select-none"
          role="img"
          aria-label="Evaluation score trend chart"
        >
          <defs>
            <linearGradient id="evalOverallFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#6366f1" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#6366f1" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {gridTicks.map((tick) => {
            const y = yFor(tick);
            return (
              <g key={tick}>
                <line
                  x1={PAD_LEFT}
                  x2={CHART_WIDTH - PAD_RIGHT}
                  y1={y}
                  y2={y}
                  stroke="#27272a"
                  strokeDasharray={tick === 0 ? undefined : '4 4'}
                  strokeWidth={1}
                />
                <text
                  x={PAD_LEFT - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-zinc-500 font-mono text-[10px]"
                >
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          })}

          {overallAreaPath && <path d={overallAreaPath} fill="url(#evalOverallFill)" />}

          {SERIES.map((s) => (
            <path
              key={s.key}
              d={buildPath(s.key)}
              fill="none"
              stroke={s.color}
              strokeWidth={s.strokeWidth}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}

          {points.map((pt, idx) => {
            const cx = xFor(idx);
            const isSelected = selectedRunId === pt.run_id;
            const isHovered = hoveredIdx === idx;
            const dateLabel = new Date(pt.created_at).toLocaleDateString(undefined, {
              month: 'short',
              day: 'numeric',
            });
            const showLabel =
              points.length <= 8 || idx === 0 || idx === points.length - 1 || idx % Math.ceil(points.length / 6) === 0;

            return (
              <g
                key={pt.run_id}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
                onClick={() => onSelectRun?.(pt.run_id)}
              >
                {(isSelected || isHovered) && (
                  <line
                    x1={cx}
                    x2={cx}
                    y1={PAD_TOP}
                    y2={PAD_TOP + innerH}
                    stroke="#6366f1"
                    strokeOpacity={0.35}
                    strokeWidth={1}
                  />
                )}
                <circle
                  cx={cx}
                  cy={yFor(pt.overall)}
                  r={isSelected || isHovered ? 5 : 3.5}
                  fill={isSelected ? '#818cf8' : '#101014'}
                  stroke="#818cf8"
                  strokeWidth={2}
                />
                <circle
                  cx={cx}
                  cy={yFor(pt.correctness)}
                  r={isHovered ? 3.5 : 2.5}
                  fill="#34d399"
                />
                <circle
                  cx={cx}
                  cy={yFor(pt.groundedness)}
                  r={isHovered ? 3.5 : 2.5}
                  fill="#fbbf24"
                />
                <rect
                  x={cx - 14}
                  y={PAD_TOP}
                  width={28}
                  height={innerH}
                  fill="transparent"
                />
                {showLabel && (
                  <text
                    x={cx}
                    y={CHART_HEIGHT - 10}
                    textAnchor="middle"
                    className="fill-zinc-500 font-mono text-[10px]"
                  >
                    #{idx + 1} · {dateLabel}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
