/**
 * Sidebar viewer listing the active explicit tool allowlist fetched from
 * `GET /api/agents/tools`, with checkboxes to narrow `enabled_tools` per run.
 */

import { ShieldAlert, ShieldCheck, Wrench } from 'lucide-react';
import type { ToolDefinition } from '../../types/api';

interface ToolsPanelProps {
  tools: ToolDefinition[];
  enabledTools: Set<string>;
  loading: boolean;
  error: string | null;
  onToggleTool: (name: string) => void;
  onEnableAll: () => void;
}

export function ToolsPanel({
  tools,
  enabledTools,
  loading,
  error,
  onToggleTool,
  onEnableAll,
}: ToolsPanelProps) {
  return (
    <aside className="forge-card flex h-full flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-3">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-accent" />
          <h2 className="text-sm font-semibold text-zinc-100">Tool Allowlist</h2>
        </div>
        <button
          type="button"
          onClick={onEnableAll}
          className="text-[11px] font-medium text-accent-hover hover:underline"
        >
          Enable all
        </button>
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-3">
        {loading && (
          <div className="rounded-lg border border-zinc-800 bg-surface-950/60 p-3 text-xs text-zinc-400">
            Loading allowlisted tools...
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-200">
            {error}
          </div>
        )}

        {!loading && !error && tools.length === 0 && (
          <div className="rounded-lg border border-zinc-800 bg-surface-950/60 p-3 text-xs text-zinc-400">
            No tools returned by server.
          </div>
        )}

        {tools.map((tool) => {
          const checked = enabledTools.has(tool.name);
          return (
            <label
              key={tool.name}
              className={`block cursor-pointer rounded-lg border p-3 transition ${
                checked
                  ? 'border-zinc-700 bg-surface-850/90'
                  : 'border-zinc-800/80 bg-surface-950/50 opacity-65 hover:opacity-90'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => onToggleTool(tool.name)}
                    className="h-3.5 w-3.5 rounded border-zinc-700 bg-surface-950 text-accent focus:ring-accent"
                  />
                  <span className="font-mono text-xs font-semibold text-zinc-100">
                    {tool.name}
                  </span>
                </div>
                <span className="rounded-full border border-zinc-800 bg-surface-950 px-2 py-0.5 text-[10px] text-zinc-400">
                  {tool.category}
                </span>
              </div>

              <p className="mt-1.5 text-[11px] leading-relaxed text-zinc-400">
                {tool.description}
              </p>

              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                {tool.requires_approval && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                    <ShieldAlert className="h-2.5 w-2.5" />
                    Requires approval
                  </span>
                )}
                {tool.parameters.map((param) => (
                  <span
                    key={param.name}
                    className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-surface-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400"
                    title={param.description}
                  >
                    <Wrench className="h-2.5 w-2.5 text-zinc-500" />
                    {param.name}
                    {param.required ? '*' : ''}
                  </span>
                ))}
              </div>
            </label>
          );
        })}
      </div>

      <div className="border-t border-zinc-800/80 bg-surface-950/60 px-4 py-2.5 text-[11px] text-zinc-500">
        {enabledTools.size} of {tools.length} tools active for the next run
      </div>
    </aside>
  );
}
