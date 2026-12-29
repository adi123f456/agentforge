import { useEffect, useState, type ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  Bot,
  Coins,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Scale,
  ShieldCheck,
  Workflow,
  X,
  type LucideIcon,
} from 'lucide-react';

interface NavItem {
  label: string;
  to: string;
  icon: LucideIcon;
}

const NAV_ITEMS: NavItem[] = [
  { label: 'Overview', to: '/', icon: LayoutDashboard },
  { label: 'Documents', to: '/documents', icon: FileText },
  { label: 'Agent Chat', to: '/chat', icon: Bot },
  { label: 'Cost & Router', to: '/cost', icon: Coins },
  { label: 'Traces', to: '/traces', icon: Activity },
  { label: 'Approvals', to: '/approvals', icon: ShieldCheck },
  { label: 'Evals', to: '/evals', icon: FlaskConical },
  { label: 'Debate', to: '/debate', icon: Scale },
  { label: 'Automations', to: '/automations', icon: Workflow },
];

interface LayoutProps {
  children: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  useEffect(() => {
    if (!sidebarOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setSidebarOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [sidebarOpen]);

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex h-16 shrink-0 items-center justify-between border-b border-zinc-800/80 px-5">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/20 text-accent ring-1 ring-accent/40">
            <Bot className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold tracking-tight text-zinc-100">AgentForge</p>
            <p className="truncate text-[11px] text-zinc-500">AI Engineering Suite</p>
          </div>
        </div>
        <button
          type="button"
          className="rounded-lg p-1.5 text-zinc-400 hover:bg-surface-800 hover:text-zinc-100 md:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close navigation"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
        {NAV_ITEMS.map(({ label, to, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={() => setSidebarOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                isActive
                  ? 'bg-accent/15 text-accent ring-1 ring-accent/30'
                  : 'text-zinc-400 hover:bg-surface-800 hover:text-zinc-100'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="shrink-0 border-t border-zinc-800/80 px-4 py-3">
        <div className="rounded-lg border border-zinc-800 bg-surface-950 px-3 py-2">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Model Tiers
          </p>
          <p className="mt-1 truncate font-mono text-[11px] text-zinc-300">
            Groq · NIM · Claude
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen w-full overflow-x-hidden bg-surface-950 text-zinc-100">
      {/* Tablet & Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 border-r border-zinc-800/80 bg-surface-900 md:block lg:w-64">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile Drawer (< md) */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 h-full w-64 max-w-[82vw] border-r border-zinc-800 bg-surface-900 shadow-2xl">
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-3 border-b border-zinc-800/80 bg-surface-950/90 px-4 backdrop-blur sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-surface-800 hover:text-zinc-100 md:hidden"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
              aria-expanded={sidebarOpen}
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="truncate text-sm font-medium text-zinc-400">Workspace</span>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <span className="forge-badge font-mono">v1.0</span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 overflow-x-hidden p-4 sm:p-6 lg:p-8">
          {children}
        </main>
      </div>
    </div>
  );
}
