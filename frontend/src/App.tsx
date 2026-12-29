import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Layout } from './components/Layout';
import { ApprovalsPage } from './pages/ApprovalsPage';
import { AutomationsPage } from './pages/AutomationsPage';
import ChatPage from './pages/ChatPage';
import { CostPage } from './pages/CostPage';
import { DebatePage } from './pages/DebatePage';
import { DocumentsPage } from './pages/DocumentsPage';
import { EvalsPage } from './pages/EvalsPage';
import { HomePage } from './pages/HomePage';
import { TracesPage } from './pages/TracesPage';

/**
 * Root router shell mounting the overview dashboard and all Stage 1 domain pages.
 */
export function App() {
  return (
    <BrowserRouter>
      <Layout>
        <ErrorBoundary>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/documents" element={<DocumentsPage />} />
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/cost" element={<CostPage />} />
            <Route path="/traces" element={<TracesPage />} />
            <Route path="/approvals" element={<ApprovalsPage />} />
            <Route path="/evals" element={<EvalsPage />} />
            <Route path="/debate" element={<DebatePage />} />
            <Route path="/automations" element={<AutomationsPage />} />
          </Routes>
        </ErrorBoundary>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
