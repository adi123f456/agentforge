/**
 * Live SSE streaming ReAct agent chat workspace (`/chat`).
 * Connects to `GET /api/agents/tools` and streams Thought/Action/Observation
 * steps, tool calls, tokens, and HITL approval pauses via `POST /api/agents/stream`.
 */

import { type FormEvent, useEffect, useRef, useState } from 'react';
import {
  Bot,
  Coins,
  Cpu,
  Send,
  Sparkles,
  Square,
  Trash2,
  User,
} from 'lucide-react';
import { api, streamSSE } from '../lib/api';
import type {
  AgentRunResponse,
  AgentStep,
  ModelTier,
  SSEEvent,
  ToolCallRecord,
  ToolDefinition,
} from '../types/api';
import {
  ApprovalBanner,
  type PendingApprovalNotice,
} from '../components/chat/ApprovalBanner';
import { StepTimeline } from '../components/chat/StepTimeline';
import { ToolsPanel } from '../components/chat/ToolsPanel';

interface ChatEntry {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  tier?: ModelTier;
  steps?: AgentStep[];
  approval?: PendingApprovalNotice | null;
  status?: 'streaming' | 'completed' | 'paused_for_approval' | 'error';
  error?: string | null;
  meta?: {
    tokens: number;
    costUsd: number;
    latencyMs: number;
    traceId?: string | null;
  };
}

const MODEL_TIERS: Array<{ value: ModelTier; label: string; provider: string }> = [
  { value: 'small', label: 'Small', provider: 'Groq' },
  { value: 'mid', label: 'Mid', provider: 'NVIDIA NIM' },
  { value: 'large', label: 'Large', provider: 'Claude' },
];

const STARTER_PROMPTS = [
  'Calculate (24 * 15) + sqrt(144)',
  'Search the web for FastAPI SSE streaming',
  'Search my uploaded documents for architecture notes',
  'List my leads from the database',
  'Send email to alice@example.com subject Weekly Sync body Sharing the Q4 summary.',
];

function upsertStep(steps: AgentStep[], incoming: AgentStep): AgentStep[] {
  const idx = steps.findIndex((s) => s.step_index === incoming.step_index && s.is_final === incoming.is_final);
  if (idx === -1) {
    return [...steps, incoming];
  }
  const copy = [...steps];
  copy[idx] = incoming;
  return copy;
}

function attachToolCall(steps: AgentStep[], stepIndex: number, call: ToolCallRecord): AgentStep[] {
  return steps.map((s) => (s.step_index === stepIndex ? { ...s, tool_call: call } : s));
}

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatEntry[]>([]);
  const [input, setInput] = useState('');
  const [tier, setTier] = useState<ModelTier>('small');
  const [maxSteps, setMaxSteps] = useState(6);
  const [isStreaming, setIsStreaming] = useState(false);

  const [tools, setTools] = useState<ToolDefinition[]>([]);
  const [enabledTools, setEnabledTools] = useState<Set<string>>(new Set());
  const [toolsLoading, setToolsLoading] = useState(true);
  const [toolsError, setToolsError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    setToolsLoading(true);
    api
      .get<ToolDefinition[]>('/api/agents/tools')
      .then((list) => {
        if (!active) return;
        setTools(list);
        setEnabledTools(new Set(list.map((t) => t.name)));
        setToolsError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setToolsError(err instanceof Error ? err.message : 'Failed to load tool allowlist.');
      })
      .finally(() => {
        if (active) setToolsLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleToggleTool = (name: string) => {
    setEnabledTools((prev) => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
  };

  const handleEnableAll = () => {
    setEnabledTools(new Set(tools.map((t) => t.name)));
  };

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  };

  const updateAssistantMessage = (id: string, updater: (prev: ChatEntry) => ChatEntry) => {
    setMessages((prev) => prev.map((item) => (item.id === id ? updater(item) : item)));
  };

  const submitPrompt = async (rawPrompt: string) => {
    const prompt = rawPrompt.trim();
    if (!prompt || isStreaming) return;

    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;
    const activeTier = tier;

    setInput('');
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', content: prompt },
      {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        tier: activeTier,
        steps: [],
        approval: null,
        status: 'streaming',
      },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;
    setIsStreaming(true);

    const enabledList =
      tools.length > 0 ? Array.from(enabledTools) : undefined;

    try {
      await streamSSE('/api/agents/stream', {
        method: 'POST',
        body: {
          prompt,
          tier: activeTier,
          max_steps: maxSteps,
          enabled_tools: enabledList,
          stream: true,
        },
        signal: controller.signal,
        onEvent: (event: SSEEvent) => {
          if (event.event === 'step') {
            const step = event.data as unknown as AgentStep;
            updateAssistantMessage(assistantMsgId, (prev) => ({
              ...prev,
              steps: upsertStep(prev.steps ?? [], step),
            }));
          } else if (event.event === 'tool_call') {
            const payload = event.data as unknown as ToolCallRecord & { step_index?: number };
            const stepIdx = typeof payload.step_index === 'number' ? payload.step_index : 0;
            updateAssistantMessage(assistantMsgId, (prev) => ({
              ...prev,
              steps: attachToolCall(prev.steps ?? [], stepIdx, payload),
            }));
          } else if (event.event === 'token') {
            const chunk = typeof event.data.token === 'string' ? event.data.token : '';
            if (chunk) {
              updateAssistantMessage(assistantMsgId, (prev) => ({
                ...prev,
                content: `${prev.content}${chunk}`,
              }));
            }
          } else if (event.event === 'approval_required') {
            const notice = event.data as unknown as PendingApprovalNotice;
            updateAssistantMessage(assistantMsgId, (prev) => ({
              ...prev,
              approval: notice,
              status: 'paused_for_approval',
            }));
          } else if (event.event === 'done') {
            const result = event.data as unknown as AgentRunResponse;
            updateAssistantMessage(assistantMsgId, (prev) => ({
              ...prev,
              content: prev.content || result.final_answer,
              steps: result.steps?.length ? result.steps : prev.steps,
              status:
                result.status === 'paused_for_approval'
                  ? 'paused_for_approval'
                  : result.status === 'failed'
                    ? 'error'
                    : 'completed',
              meta: {
                tokens: result.usage?.total_tokens ?? 0,
                costUsd: result.cost_usd ?? 0,
                latencyMs: result.latency_ms ?? 0,
                traceId: result.trace_id,
              },
            }));
          } else if (event.event === 'error') {
            const errMsg =
              typeof event.data.message === 'string'
                ? event.data.message
                : 'Agent run encountered an unexpected error.';
            updateAssistantMessage(assistantMsgId, (prev) => ({
              ...prev,
              status: 'error',
              error: errMsg,
            }));
          }
        },
      });
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        updateAssistantMessage(assistantMsgId, (prev) => ({
          ...prev,
          status: 'completed',
          content: prev.content || 'Streaming stopped by user.',
        }));
      } else {
        const message = err instanceof Error ? err.message : 'Unable to reach agent stream endpoint.';
        updateAssistantMessage(assistantMsgId, (prev) => ({
          ...prev,
          status: 'error',
          error: message,
        }));
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setIsStreaming(false);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitPrompt(input);
  };

  return (
    <div className="mx-auto flex h-[calc(100vh-4rem)] max-w-7xl flex-col gap-4">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-zinc-50">
            <Sparkles className="h-6 w-6 text-accent" />
            ReAct Agent Studio
          </h1>
          <p className="mt-0.5 text-sm text-zinc-400">
            Live SSE Thought / Action / Observation workspace with allowlisted tools and HITL gates.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-zinc-800 bg-surface-900 p-1">
            {MODEL_TIERS.map((option) => (
              <button
                key={option.value}
                type="button"
                onClick={() => setTier(option.value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  tier === option.value
                    ? 'bg-accent text-white'
                    : 'text-zinc-400 hover:text-zinc-100'
                }`}
                title={`Route requests to ${option.provider}`}
              >
                {option.label}
                <span className="ml-1 hidden text-[10px] opacity-75 sm:inline">
                  {option.provider}
                </span>
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-surface-900 px-2.5 py-1.5 text-xs text-zinc-400">
            <span>Max steps</span>
            <input
              type="number"
              min={1}
              max={20}
              value={maxSteps}
              onChange={(e) => setMaxSteps(Math.max(1, Math.min(20, Number(e.target.value) || 6)))}
              className="w-10 bg-transparent text-right font-mono text-zinc-100 focus:outline-none"
            />
          </label>

          {messages.length > 0 && (
            <button
              type="button"
              onClick={() => setMessages([])}
              className="forge-btn-ghost px-2.5 py-1.5 text-xs"
              title="Clear conversation"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>
      </header>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-12">
        <section className="forge-card flex min-h-0 flex-col overflow-hidden lg:col-span-8">
          <div className="flex-1 space-y-4 overflow-y-auto p-4">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-accent/30 bg-accent/10 text-accent">
                  <Bot className="h-6 w-6" />
                </div>
                <h2 className="mt-4 text-base font-semibold text-zinc-100">
                  Run a tool-augmented agent session
                </h2>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-zinc-400">
                  Watch the agent think step-by-step, invoke allowlisted tools with schema
                  validation, and pause safely for approval on risky actions.
                </p>

                <div className="mt-6 flex max-w-2xl flex-wrap justify-center gap-2">
                  {STARTER_PROMPTS.map((starter) => (
                    <button
                      key={starter}
                      type="button"
                      onClick={() => void submitPrompt(starter)}
                      className="rounded-lg border border-zinc-800 bg-surface-950/70 px-3 py-2 text-left text-xs text-zinc-300 transition hover:border-accent/50 hover:text-zinc-50"
                    >
                      {starter}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  {msg.role === 'assistant' && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-accent/30 bg-accent/10 text-accent">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}

                  <div
                    className={`max-w-[88%] space-y-2.5 ${
                      msg.role === 'user'
                        ? 'rounded-2xl rounded-tr-sm border border-accent/30 bg-accent/15 px-4 py-2.5 text-sm text-zinc-100'
                        : 'min-w-0 flex-1'
                    }`}
                  >
                    {msg.role === 'user' ? (
                      <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
                    ) : (
                      <>
                        {(msg.steps?.length || msg.status === 'streaming') && (
                          <StepTimeline
                            steps={msg.steps ?? []}
                            isStreaming={msg.status === 'streaming'}
                            defaultOpen={msg.status === 'streaming' || msg.status === 'paused_for_approval'}
                          />
                        )}

                        {msg.approval && <ApprovalBanner notice={msg.approval} />}

                        {msg.error && (
                          <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-200">
                            {msg.error}
                          </div>
                        )}

                        {msg.content && (
                          <div className="rounded-xl border border-zinc-800/80 bg-surface-950/70 px-4 py-3 text-sm leading-relaxed text-zinc-100">
                            <p className="whitespace-pre-wrap break-words">{msg.content}</p>
                          </div>
                        )}

                        {msg.meta && (
                          <div className="flex flex-wrap items-center gap-3 px-1 text-[11px] text-zinc-500">
                            <span className="inline-flex items-center gap-1">
                              <Cpu className="h-3 w-3" />
                              {msg.tier ?? tier}
                            </span>
                            <span>{msg.meta.tokens} tokens</span>
                            <span className="inline-flex items-center gap-1">
                              <Coins className="h-3 w-3" />${msg.meta.costUsd.toFixed(6)}
                            </span>
                            <span className="font-mono">{msg.meta.latencyMs.toFixed(0)}ms</span>
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {msg.role === 'user' && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-zinc-800 bg-surface-850 text-zinc-300">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              ))
            )}
            <div ref={bottomRef} />
          </div>

          <form
            onSubmit={handleSubmit}
            className="flex items-center gap-2 border-t border-zinc-800/80 bg-surface-950/70 p-3"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask the agent to calculate, search docs, read DB, search web, or draft an email..."
              className="forge-input flex-1"
              disabled={isStreaming}
            />
            {isStreaming ? (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-2 text-sm font-medium text-red-200 transition hover:bg-red-500/20"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="forge-btn-primary"
              >
                <Send className="h-4 w-4" />
                Run
              </button>
            )}
          </form>
        </section>

        <div className="min-h-0 lg:col-span-4">
          <ToolsPanel
            tools={tools}
            enabledTools={enabledTools}
            loading={toolsLoading}
            error={toolsError}
            onToggleTool={handleToggleTool}
            onEnableAll={handleEnableAll}
          />
        </div>
      </div>
    </div>
  );
}
