import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { HomePage } from './pages/HomePage';

function ModulePendingNotice({ routeName }: { routeName: string }) {
  return (
    <div className="forge-card mx-auto mt-12 max-w-lg p-8 text-center">
      <p className="font-mono text-xs uppercase tracking-wider text-accent">Stage 1 Module</p>
      <h2 className="mt-2 text-xl font-semibold text-zinc-100">{routeName}</h2>
      <p className="mt-2 text-sm text-zinc-400">
        This route is reserved for its Stage 1 domain page and will be mounted during integration.
      </p>
      <Link to="/" className="forge-btn-ghost mt-6">
        Back to Overview
      </Link>
    </div>
  );
}

/**
 * Root router shell. Stage 2 Integrator replaces the reserved routes below
 * with each Stage 1 domain's exported page component.
 */
export function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/documents" element={<ModulePendingNotice routeName="Documents (RAG)" />} />
          <Route path="/chat" element={<ModulePendingNotice routeName="Agent Chat (ReAct)" />} />
          <Route path="/cost" element={<ModulePendingNotice routeName="Cost & Router" />} />
          <Route path="/traces" element={<ModulePendingNotice routeName="Observability Traces" />} />
          <Route path="/approvals" element={<ModulePendingNotice routeName="HITL Approvals" />} />
          <Route path="/evals" element={<ModulePendingNotice routeName="Automated Evals" />} />
          <Route path="/debate" element={<ModulePendingNotice routeName="Multi-Agent Debate" />} />
          <Route path="/automations" element={<ModulePendingNotice routeName="Automations & Leads" />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
