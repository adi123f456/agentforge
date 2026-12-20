-- AgentForge Initial Database Schema (Supabase / PostgreSQL + pgvector)
-- Enables pgcrypto and vector extensions, defines all domain tables with
-- hybrid retrieval indexes, updated_at triggers, and strict auth.uid() RLS.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Shared updated_at trigger helper
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

-- ============================================================================
-- 1. Users (profile mirror linked to Supabase auth.users)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.users (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    email TEXT UNIQUE NOT NULL,
    display_name TEXT,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TRIGGER trg_users_updated_at
    BEFORE UPDATE ON public.users
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 2. Documents (ingested files for RAG)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT 'application/pdf',
    file_size BIGINT NOT NULL DEFAULT 0 CHECK (file_size >= 0),
    page_count INT NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('processing', 'ready', 'failed')),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_user_created
    ON public.documents (user_id, created_at DESC);

CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON public.documents
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 3. Chunks (hybrid full-text + pgvector HNSW cosine retrieval)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL CHECK (chunk_index >= 0),
    page_number INT NOT NULL DEFAULT 1 CHECK (page_number >= 1),
    content TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding vector(384),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_user_doc
    ON public.chunks (user_id, document_id);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON public.chunks USING GIN (tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON public.chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TRIGGER trg_chunks_updated_at
    BEFORE UPDATE ON public.chunks
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 4. Conversations (multi-turn chat and agent sessions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_tier TEXT NOT NULL DEFAULT 'small' CHECK (model_tier IN ('small', 'mid', 'large')),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
    ON public.conversations (user_id, updated_at DESC);

CREATE TRIGGER trg_conversations_updated_at
    BEFORE UPDATE ON public.conversations
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 5. Memories (short-term, long-term, and summary vector memories)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES public.conversations(id) ON DELETE SET NULL,
    memory_type TEXT NOT NULL CHECK (memory_type IN ('short', 'long', 'summary')),
    content TEXT NOT NULL,
    embedding vector(384),
    importance DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (importance >= 0.0 AND importance <= 1.0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memories_user_type
    ON public.memories (user_id, memory_type, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw
    ON public.memories USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TRIGGER trg_memories_updated_at
    BEFORE UPDATE ON public.memories
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 6. Approvals (Human-in-the-Loop paused tool executions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.approvals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES public.conversations(id) ON DELETE SET NULL,
    tool_name TEXT NOT NULL,
    tool_args JSONB NOT NULL DEFAULT '{}'::jsonb,
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'edited')),
    paused_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    edited_args JSONB,
    reviewer_note TEXT,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_approvals_user_status
    ON public.approvals (user_id, status, created_at DESC);

CREATE TRIGGER trg_approvals_updated_at
    BEFORE UPDATE ON public.approvals
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 7. Traces (LLM/agent observability with spans, tokens, cost, latency)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.traces (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    session_id TEXT,
    input_summary TEXT NOT NULL DEFAULT '',
    output_summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'error', 'running')),
    model_tier TEXT CHECK (model_tier IN ('small', 'mid', 'large')),
    provider TEXT,
    model TEXT,
    prompt_tokens INT NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
    completion_tokens INT NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
    total_tokens INT NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    spans JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_user_created
    ON public.traces (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_traces_session
    ON public.traces (user_id, session_id);

CREATE TRIGGER trg_traces_updated_at
    BEFORE UPDATE ON public.traces
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 8. Eval Runs (automated evaluation datasets, scores, and case results)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.eval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    dataset_name TEXT NOT NULL,
    model_tier TEXT NOT NULL DEFAULT 'small' CHECK (model_tier IN ('small', 'mid', 'large')),
    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('running', 'completed', 'failed')),
    case_count INT NOT NULL DEFAULT 0 CHECK (case_count >= 0),
    scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    results JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_user_dataset
    ON public.eval_runs (user_id, dataset_name, created_at DESC);

CREATE TRIGGER trg_eval_runs_updated_at
    BEFORE UPDATE ON public.eval_runs
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 9. Automations (declarative multi-step workflow definitions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.automations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    trigger_type TEXT NOT NULL CHECK (trigger_type IN ('webhook', 'schedule', 'manual', 'event')),
    trigger_config JSONB NOT NULL DEFAULT '{}'::jsonb,
    steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    webhook_secret TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_automations_user_active
    ON public.automations (user_id, is_active, created_at DESC);

CREATE TRIGGER trg_automations_updated_at
    BEFORE UPDATE ON public.automations
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 10. Automation Runs (idempotent execution log with retry tracking)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.automation_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    automation_id UUID NOT NULL REFERENCES public.automations(id) ON DELETE CASCADE,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    retry_count INT NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    max_retries INT NOT NULL DEFAULT 3 CHECK (max_retries >= 0),
    trigger_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    step_outputs JSONB NOT NULL DEFAULT '[]'::jsonb,
    error TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_automation_runs_user_auto
    ON public.automation_runs (user_id, automation_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_automation_runs_status
    ON public.automation_runs (user_id, status);

CREATE TRIGGER trg_automation_runs_updated_at
    BEFORE UPDATE ON public.automation_runs
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- 11. Leads (lead capture and AI scoring records)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.leads (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    company TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'manual',
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'qualified', 'contacted', 'converted', 'disqualified')),
    score DOUBLE PRECISION CHECK (score IS NULL OR (score >= 0.0 AND score <= 100.0)),
    tier TEXT CHECK (tier IS NULL OR tier IN ('hot', 'warm', 'cold')),
    score_reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_leads_user_status
    ON public.leads (user_id, status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_leads_user_score
    ON public.leads (user_id, score DESC NULLS LAST);

CREATE TRIGGER trg_leads_updated_at
    BEFORE UPDATE ON public.leads
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============================================================================
-- Row Level Security (RLS): strict per-user isolation via auth.uid()
-- ============================================================================
ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.approvals ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.eval_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.automations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.automation_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.leads ENABLE ROW LEVEL SECURITY;

-- users policies (auth.uid() = id)
CREATE POLICY users_select_own ON public.users
    FOR SELECT USING (auth.uid() = id);
CREATE POLICY users_insert_own ON public.users
    FOR INSERT WITH CHECK (auth.uid() = id);
CREATE POLICY users_update_own ON public.users
    FOR UPDATE USING (auth.uid() = id) WITH CHECK (auth.uid() = id);
CREATE POLICY users_delete_own ON public.users
    FOR DELETE USING (auth.uid() = id);

-- documents policies
CREATE POLICY documents_select_own ON public.documents
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY documents_insert_own ON public.documents
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY documents_update_own ON public.documents
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY documents_delete_own ON public.documents
    FOR DELETE USING (auth.uid() = user_id);

-- chunks policies
CREATE POLICY chunks_select_own ON public.chunks
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY chunks_insert_own ON public.chunks
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY chunks_update_own ON public.chunks
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY chunks_delete_own ON public.chunks
    FOR DELETE USING (auth.uid() = user_id);

-- conversations policies
CREATE POLICY conversations_select_own ON public.conversations
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY conversations_insert_own ON public.conversations
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY conversations_update_own ON public.conversations
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY conversations_delete_own ON public.conversations
    FOR DELETE USING (auth.uid() = user_id);

-- memories policies
CREATE POLICY memories_select_own ON public.memories
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY memories_insert_own ON public.memories
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY memories_update_own ON public.memories
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY memories_delete_own ON public.memories
    FOR DELETE USING (auth.uid() = user_id);

-- approvals policies
CREATE POLICY approvals_select_own ON public.approvals
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY approvals_insert_own ON public.approvals
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY approvals_update_own ON public.approvals
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY approvals_delete_own ON public.approvals
    FOR DELETE USING (auth.uid() = user_id);

-- traces policies
CREATE POLICY traces_select_own ON public.traces
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY traces_insert_own ON public.traces
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY traces_update_own ON public.traces
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY traces_delete_own ON public.traces
    FOR DELETE USING (auth.uid() = user_id);

-- eval_runs policies
CREATE POLICY eval_runs_select_own ON public.eval_runs
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY eval_runs_insert_own ON public.eval_runs
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY eval_runs_update_own ON public.eval_runs
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY eval_runs_delete_own ON public.eval_runs
    FOR DELETE USING (auth.uid() = user_id);

-- automations policies
CREATE POLICY automations_select_own ON public.automations
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY automations_insert_own ON public.automations
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY automations_update_own ON public.automations
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY automations_delete_own ON public.automations
    FOR DELETE USING (auth.uid() = user_id);

-- automation_runs policies
CREATE POLICY automation_runs_select_own ON public.automation_runs
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY automation_runs_insert_own ON public.automation_runs
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY automation_runs_update_own ON public.automation_runs
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY automation_runs_delete_own ON public.automation_runs
    FOR DELETE USING (auth.uid() = user_id);

-- leads policies
CREATE POLICY leads_select_own ON public.leads
    FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY leads_insert_own ON public.leads
    FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY leads_update_own ON public.leads
    FOR UPDATE USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
CREATE POLICY leads_delete_own ON public.leads
    FOR DELETE USING (auth.uid() = user_id);

-- ============================================================================
-- RPC Helpers for Hybrid Chunk Search & Memory Vector Search
-- ============================================================================
CREATE OR REPLACE FUNCTION public.match_chunks_hybrid(
    query_text TEXT,
    query_embedding vector(384),
    match_count INT DEFAULT 6,
    p_document_ids UUID[] DEFAULT NULL,
    rrf_k INT DEFAULT 60
)
RETURNS TABLE (
    id UUID,
    document_id UUID,
    chunk_index INT,
    page_number INT,
    content TEXT,
    metadata JSONB,
    score DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
WITH vector_matches AS (
    SELECT
        c.id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding) AS rank_ix
    FROM public.chunks c
    WHERE c.user_id = auth.uid()
      AND c.embedding IS NOT NULL
      AND (p_document_ids IS NULL OR c.document_id = ANY(p_document_ids))
    ORDER BY c.embedding <=> query_embedding
    LIMIT GREATEST(match_count * 4, 20)
),
keyword_matches AS (
    SELECT
        c.id,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text)) DESC) AS rank_ix
    FROM public.chunks c
    WHERE c.user_id = auth.uid()
      AND c.tsv @@ websearch_to_tsquery('english', query_text)
      AND (p_document_ids IS NULL OR c.document_id = ANY(p_document_ids))
    ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text)) DESC
    LIMIT GREATEST(match_count * 4, 20)
),
fused AS (
    SELECT
        COALESCE(v.id, k.id) AS id,
        COALESCE(1.0 / (rrf_k + v.rank_ix), 0.0) +
        COALESCE(1.0 / (rrf_k + k.rank_ix), 0.0) AS rrf_score
    FROM vector_matches v
    FULL OUTER JOIN keyword_matches k ON v.id = k.id
)
SELECT
    c.id,
    c.document_id,
    c.chunk_index,
    c.page_number,
    c.content,
    c.metadata,
    f.rrf_score::DOUBLE PRECISION AS score
FROM fused f
JOIN public.chunks c ON c.id = f.id
WHERE c.user_id = auth.uid()
ORDER BY f.rrf_score DESC
LIMIT match_count;
$$;

CREATE OR REPLACE FUNCTION public.match_memories(
    query_embedding vector(384),
    match_count INT DEFAULT 5,
    p_memory_type TEXT DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    conversation_id UUID,
    memory_type TEXT,
    content TEXT,
    importance DOUBLE PRECISION,
    metadata JSONB,
    similarity DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
SELECT
    m.id,
    m.conversation_id,
    m.memory_type,
    m.content,
    m.importance,
    m.metadata,
    (1 - (m.embedding <=> query_embedding))::DOUBLE PRECISION AS similarity
FROM public.memories m
WHERE m.user_id = auth.uid()
  AND m.embedding IS NOT NULL
  AND (p_memory_type IS NULL OR m.memory_type = p_memory_type)
ORDER BY m.embedding <=> query_embedding
LIMIT match_count;
$$;
