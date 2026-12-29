import type { ReactNode } from 'react';
import {
  AlertCircle,
  Clock,
  Inbox,
  KeyRound,
  Loader2,
  RefreshCw,
  WifiOff,
  X,
  type LucideIcon,
} from 'lucide-react';
import { ApiClientError } from '../lib/api';

export type ErrorKind = 'rate_limit' | 'cold_start' | 'auth' | 'generic';

export interface FriendlyError {
  kind: ErrorKind;
  title: string;
  message: string;
  detail?: string;
}

function extractRetryAfter(err: unknown, rawMessage: string): string | null {
  if (err instanceof ApiClientError && err.details) {
    const retryAfter = err.details.retry_after ?? err.details.retryAfter;
    if (typeof retryAfter === 'number' || typeof retryAfter === 'string') {
      return `${retryAfter}s`;
    }
  }
  const match = rawMessage.match(/retry[- ]after[:\s]+(\d+)\s*s?/i);
  return match ? `${match[1]}s` : null;
}

/**
 * Classifies API/network errors into user-friendly, actionable messages
 * for free-tier rate limits (429), cold starts/timeouts (502/503/504/network),
 * and authentication errors (401/403).
 */
export function parseFriendlyError(
  error: unknown,
  fallback = 'Something went wrong. Please try again.',
): FriendlyError {
  const status = error instanceof ApiClientError ? error.status : undefined;
  const code = error instanceof ApiClientError ? error.code.toLowerCase() : '';
  const rawMessage =
    error instanceof Error
      ? error.message
      : typeof error === 'string'
        ? error
        : fallback;
  const lower = rawMessage.toLowerCase();

  // 429 Rate limit
  if (
    status === 429 ||
    code.includes('rate_limit') ||
    lower.includes('429') ||
    lower.includes('rate limit') ||
    lower.includes('too many requests') ||
    lower.includes('quota')
  ) {
    const retryAfter = extractRetryAfter(error, rawMessage);
    return {
      kind: 'rate_limit',
      title: 'Free-tier rate limit reached',
      message: retryAfter
        ? `Provider quota is temporarily throttled. Wait ~${retryAfter} and retry, or switch to another model tier.`
        : 'Provider quota is temporarily throttled. Wait a few seconds and retry, or switch to another model tier.',
      detail: rawMessage,
    };
  }

  // 401 / 403 Authentication
  if (
    status === 401 ||
    status === 403 ||
    code.includes('auth') ||
    code.includes('unauthorized') ||
    lower.includes('401') ||
    lower.includes('unauthorized') ||
    lower.includes('invalid token') ||
    lower.includes('expired token') ||
    lower.includes('jwt')
  ) {
    return {
      kind: 'auth',
      title: 'Authentication required',
      message:
        'Your session token is missing, invalid, or expired. Sign in again or configure a valid access token to continue.',
      detail: rawMessage,
    };
  }

  // 502 / 503 / 504 / Timeout / Network cold start
  if (
    status === 502 ||
    status === 503 ||
    status === 504 ||
    code.includes('timeout') ||
    code.includes('unavailable') ||
    lower.includes('502') ||
    lower.includes('503') ||
    lower.includes('504') ||
    lower.includes('timeout') ||
    lower.includes('timed out') ||
    lower.includes('cold start') ||
    lower.includes('failed to fetch') ||
    lower.includes('networkerror') ||
    lower.includes('load failed') ||
    lower.includes('econnrefused')
  ) {
    return {
      kind: 'cold_start',
      title: 'Service warming up or temporarily unreachable',
      message:
        'The backend or free-tier LLM provider may be experiencing a cold start or network timeout. Please retry in a few seconds.',
      detail: rawMessage,
    };
  }

  return {
    kind: 'generic',
    title: 'Request failed',
    message: rawMessage || fallback,
  };
}

interface StatusBannerProps {
  error?: unknown;
  title?: string;
  message?: string;
  onRetry?: () => void;
  onDismiss?: () => void;
  compact?: boolean;
  className?: string;
}

const VARIANT_STYLES: Record<
  ErrorKind,
  { container: string; iconColor: string; titleColor: string; Icon: LucideIcon }
> = {
  rate_limit: {
    container: 'border-amber-500/35 bg-amber-500/10 text-amber-200',
    iconColor: 'text-amber-400',
    titleColor: 'text-amber-100',
    Icon: Clock,
  },
  cold_start: {
    container: 'border-amber-500/35 bg-amber-500/10 text-amber-200',
    iconColor: 'text-amber-400',
    titleColor: 'text-amber-100',
    Icon: WifiOff,
  },
  auth: {
    container: 'border-rose-500/35 bg-rose-500/10 text-rose-200',
    iconColor: 'text-rose-400',
    titleColor: 'text-rose-100',
    Icon: KeyRound,
  },
  generic: {
    container: 'border-rose-500/35 bg-rose-500/10 text-rose-200',
    iconColor: 'text-rose-400',
    titleColor: 'text-rose-100',
    Icon: AlertCircle,
  },
};

export function StatusBanner({
  error,
  title,
  message,
  onRetry,
  onDismiss,
  compact = false,
  className = '',
}: StatusBannerProps) {
  if (!error && !message) return null;

  const parsed = error ? parseFriendlyError(error) : { kind: 'generic' as const, title: title ?? 'Notice', message: message ?? '' };
  const resolvedTitle = title ?? parsed.title;
  const resolvedMessage = message ?? parsed.message;
  const style = VARIANT_STYLES[parsed.kind];
  const Icon = style.Icon;

  return (
    <div
      role="alert"
      className={`flex flex-col gap-3 rounded-xl border ${style.container} ${
        compact ? 'px-3.5 py-2.5 text-xs' : 'px-4 py-3.5 text-sm'
      } sm:flex-row sm:items-start sm:justify-between ${className}`}
    >
      <div className="flex min-w-0 items-start gap-2.5">
        <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${style.iconColor}`} />
        <div className="min-w-0 space-y-0.5">
          {resolvedTitle && (
            <p className={`font-semibold ${style.titleColor} ${compact ? 'text-xs' : 'text-sm'}`}>
              {resolvedTitle}
            </p>
          )}
          <p className="break-words leading-relaxed opacity-90">{resolvedMessage}</p>
          {parsed.detail && parsed.detail !== resolvedMessage && !compact && (
            <p className="truncate font-mono text-[11px] opacity-70" title={parsed.detail}>
              Details: {parsed.detail}
            </p>
          )}
        </div>
      </div>

      {(onRetry || onDismiss) && (
        <div className="flex shrink-0 items-center gap-2 self-end sm:self-center">
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="inline-flex items-center gap-1.5 rounded-lg border border-current/25 bg-black/20 px-2.5 py-1 text-xs font-medium transition hover:bg-black/35"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </button>
          )}
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss notification"
              className="rounded-lg p-1 opacity-75 transition hover:bg-black/25 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}
    </div>
  );
}

interface EmptyStateProps {
  icon?: LucideIcon;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}

export function EmptyState({
  icon: Icon = Inbox,
  title,
  description,
  action,
  className = '',
}: EmptyStateProps) {
  return (
    <div
      className={`forge-card flex flex-col items-center justify-center px-6 py-14 text-center ${className}`}
    >
      <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-zinc-800 bg-surface-950 text-zinc-500">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="mt-4 text-sm font-semibold text-zinc-100">{title}</h3>
      {description && (
        <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-400">{description}</p>
      )}
      {action && <div className="mt-5 flex flex-wrap justify-center gap-2.5">{action}</div>}
    </div>
  );
}

interface LoadingStateProps {
  label?: string;
  variant?: 'spinner' | 'skeleton';
  rows?: number;
  className?: string;
}

export function LoadingState({
  label = 'Loading...',
  variant = 'spinner',
  rows = 3,
  className = '',
}: LoadingStateProps) {
  if (variant === 'skeleton') {
    return (
      <div className={`forge-card space-y-3 p-5 ${className}`} aria-busy="true" aria-label={label}>
        {Array.from({ length: rows }).map((_, idx) => (
          <div
            key={idx}
            className="h-4 animate-pulse rounded bg-zinc-800/80"
            style={{ width: `${Math.max(45, 95 - idx * 15)}%` }}
          />
        ))}
      </div>
    );
  }

  return (
    <div
      className={`forge-card flex items-center justify-center gap-2.5 px-6 py-14 text-sm text-zinc-400 ${className}`}
      aria-busy="true"
    >
      <Loader2 className="h-4 w-4 animate-spin text-accent" />
      <span>{label}</span>
    </div>
  );
}
