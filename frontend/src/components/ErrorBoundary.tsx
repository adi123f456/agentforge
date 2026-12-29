import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, Home, RefreshCw } from 'lucide-react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

/**
 * Top-level route error boundary preventing uncaught render exceptions
 * from blanking the entire AgentForge workspace.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    error: null,
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Keep diagnostic trace in browser console without leaking secrets to UI.
    console.error('AgentForge ErrorBoundary caught:', error, info.componentStack);
  }

  private handleReset = () => {
    this.setState({ hasError: false, error: null });
  };

  private handleGoHome = () => {
    this.setState({ hasError: false, error: null });
    window.location.assign('/');
  };

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="flex min-h-[60vh] items-center justify-center p-4">
        <div className="forge-card w-full max-w-lg space-y-4 border-rose-500/30 p-6 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-rose-500/30 bg-rose-500/10 text-rose-400">
            <AlertTriangle className="h-6 w-6" />
          </div>
          <div className="space-y-1.5">
            <h2 className="text-lg font-semibold text-zinc-100">Something went wrong</h2>
            <p className="text-xs leading-relaxed text-zinc-400">
              This view encountered an unexpected rendering error. You can retry rendering or
              return to the Control Plane overview.
            </p>
          </div>
          {this.state.error?.message && (
            <div className="rounded-lg border border-zinc-800 bg-surface-950 px-3 py-2 text-left font-mono text-[11px] text-rose-300 break-words">
              {this.state.error.message}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
            <button
              type="button"
              onClick={this.handleReset}
              className="forge-btn-primary text-xs"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Try Again
            </button>
            <button
              type="button"
              onClick={this.handleGoHome}
              className="forge-btn-ghost text-xs"
            >
              <Home className="h-3.5 w-3.5" />
              Overview
            </button>
          </div>
        </div>
      </div>
    );
  }
}
