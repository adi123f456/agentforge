/**
 * Live provider health cards displaying credential status, circuit-breaker state,
 * average latency, failure rate, and recent error details.
 */

import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import {
  providerDisplayName,
  tierBadgeClasses,
  type DetailedProviderHealth,
} from './types';

interface ProviderHealthCardsProps {
  providers: DetailedProviderHealth[];
  loading: boolean;
}

export function ProviderHealthCards({ providers, loading }: ProviderHealthCardsProps) {
  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-zinc-100">Provider Health &amp; Circuit Breakers</h2>
        <span className="text-xs text-zinc-500">Live failure tracking and failover readiness</span>
      </div>

      {loading && providers.length === 0 ? (
        <div className="grid gap-4 md:grid-cols-3">
          {[0, 1, 2].map((idx) => (
            <div key={idx} className="forge-card h-36 animate-pulse p-5" />
          ))}
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-3">
          {providers.map((item) => {
            const failureRatePct = ((item.failure_rate ?? 0) * 100).toFixed(1);
            const isHealthy = item.healthy && !item.circuit_open;

            return (
              <div key={`${item.provider}-${item.tier}`} className="forge-card flex flex-col justify-between p-5">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-zinc-100">
                        {providerDisplayName(item.provider)}
                      </h3>
                      <p className="mt-0.5 truncate font-mono text-[11px] text-zinc-500" title={item.model}>
                        {item.model}
                      </p>
                    </div>
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium ${tierBadgeClasses(
                        item.tier,
                      )}`}
                    >
                      {item.tier}
                    </span>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center gap-2">
                    {!item.configured ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-zinc-700 bg-zinc-800/80 px-2.5 py-0.5 text-[11px] font-medium text-zinc-300">
                        <AlertTriangle className="h-3 w-3 text-amber-400" />
                        Not Configured
                      </span>
                    ) : item.circuit_open ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 text-[11px] font-medium text-rose-300">
                        <ShieldAlert className="h-3 w-3" />
                        Circuit Open
                      </span>
                    ) : isHealthy ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                        <CheckCircle2 className="h-3 w-3" />
                        Healthy
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
                        <AlertTriangle className="h-3 w-3" />
                        Degraded
                      </span>
                    )}
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-3 gap-2 border-t border-zinc-800/80 pt-3 text-xs">
                  <div>
                    <p className="text-[10px] uppercase tracking-wider text-zinc-500">Avg Latency</p>
                    <p className="mt-0.5 font-mono text-zinc-200">
                      {item.latency_ms !== null && item.latency_ms !== undefined
                        ? `${item.latency_ms.toFixed(0)} ms`
                        : '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-[10px] uppercase tracking-wider text-zinc-500">Fail Rate</p>
                    <p className="mt-0.5 font-mono text-zinc-200">{failureRatePct}%</p>
                  </div>
                  <div>
                    <p className="text-[10px] uppercase tracking-wider text-zinc-500">Requests</p>
                    <p className="mt-0.5 font-mono text-zinc-200">
                      {item.total_requests ?? 0}
                    </p>
                  </div>
                </div>

                {item.error && (
                  <p className="mt-3 truncate rounded border border-rose-500/20 bg-rose-500/5 px-2.5 py-1.5 font-mono text-[11px] text-rose-300" title={item.error}>
                    {item.error}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
