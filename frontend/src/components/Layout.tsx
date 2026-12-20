import { useState, type ReactNode } from 'react';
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

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex h-16 items-center justify-between border-b border-zinc-800/80 px-5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/20 text-accent ring-1 ring-accent/40">
            <Bot className="h-4 w-4" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-zinc-100">AgentForge</p>
            <p className="text-[11px] text-zinc-500">AI Engineering Suite</p>
          </div>
        </div>
        <button
          type="button"
          className="rounded-lg p-1.5 text-zinc-400 hover:bg-surface-800 hover:text-zinc-100 lg:hidden"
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
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-zinc-800/80 px-4 py-3">
        <div className="rounded-lg border border-zinc-800 bg-surface-950 px-3 py-2">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Model Tiers
          </p>
          <p className="mt-1 font-mono text-[11px] text-zinc-300">
            Groq · NIM · Claude
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-surface-950 text-zinc-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-zinc-800/80 bg-surface-900 lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 w-64 border-r border-zinc-800 bg-surface-900">
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-zinc-800/80 bg-surface-950/90 px-4 backdrop-blur lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-surface-800 hover:text-zinc-100 lg:hidden"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm text-zinc-400">Workspace</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="forge-badge font-mono">Stage 0</span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 lg:p-8">{children}</main>
      </div>
    </div>
  );
}
