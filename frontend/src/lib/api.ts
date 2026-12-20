/**
 * Typed HTTP + SSE API client for AgentForge.
 * Reads base URL from `VITE_API_BASE_URL` (defaults to same-origin Vite proxy)
 * and attaches the Supabase bearer token from storage when present.
 */

import type { ApiError, HealthResponse, SSEEvent } from '../types/api';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');
const TOKEN_STORAGE_KEY = 'agentforge_access_token';

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;

  constructor(status: number, error: ApiError) {
    super(error.message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = error.code;
    this.details = error.details;
  }
}

export function getAuthToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      window.localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Storage unavailable (private browsing or SSR).
  }
}

function buildHeaders(extra?: HeadersInit, isFormData = false): Headers {
  const headers = new Headers(extra);
  if (!isFormData && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const token = getAuthToken();
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  return headers;
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  try {
    const body = (await response.json()) as Partial<ApiError>;
    if (body && typeof body.code === 'string' && typeof body.message === 'string') {
      return new ApiClientError(response.status, {
        code: body.code,
        message: body.message,
        details: body.details ?? {},
      });
    }
  } catch {
    // Fall back to HTTP status text.
  }
  return new ApiClientError(response.status, {
    code: `http_${response.status}`,
    message: response.statusText || `Request failed with status ${response.status}`,
    details: {},
  });
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const isFormData = options.body instanceof FormData;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: buildHeaders(options.headers, isFormData),
  });

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) =>
    apiRequest<T>(path, { method: 'GET', signal }),
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) =>
    apiRequest<T>(path, {
      method: 'POST',
      body: body instanceof FormData ? body : body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    }),
  patch: <T>(path: string, body?: unknown, signal?: AbortSignal) =>
    apiRequest<T>(path, {
      method: 'PATCH',
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    }),
  delete: <T>(path: string, signal?: AbortSignal) =>
    apiRequest<T>(path, { method: 'DELETE', signal }),
  health: (signal?: AbortSignal) => apiRequest<HealthResponse>('/health', { signal }),
};

export interface StreamSSEOptions {
  method?: 'GET' | 'POST';
  body?: unknown;
  signal?: AbortSignal;
  onEvent: (event: SSEEvent) => void;
}

/**
 * Consume a Server-Sent Events stream over `fetch` (supports POST bodies and
 * Bearer auth headers). Emits parsed `SSEEvent` frames to `onEvent`.
 */
export async function streamSSE(path: string, options: StreamSSEOptions): Promise<void> {
  const { method = 'POST', body, signal, onEvent } = options;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers: buildHeaders({ Accept: 'text/event-stream' }),
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });

  if (!response.ok || !response.body) {
    throw await parseErrorResponse(response);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const flushBlock = (rawBlock: string): void => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = 'message';
    let id: string | undefined;
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('id:')) {
        id = line.slice(3).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      parsed = { raw: rawData };
    }

    onEvent({
      event: eventName as SSEEvent['event'],
      data: parsed,
      id,
    });
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? '';
    for (const block of blocks) {
      flushBlock(block);
    }
  }

  if (buffer.trim()) {
    flushBlock(buffer);
  }
}
