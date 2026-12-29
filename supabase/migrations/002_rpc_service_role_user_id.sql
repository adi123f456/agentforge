-- Allow backend service_role calls (where auth.uid() is NULL) to scope
-- hybrid chunk search and memory vector search by p_user_id, while still
-- enforcing auth.uid() whenever a user JWT is present.

DROP FUNCTION IF EXISTS public.match_chunks_hybrid(TEXT, vector, INT, UUID[], INT);
CREATE OR REPLACE FUNCTION public.match_chunks_hybrid(
    query_text TEXT,
    query_embedding vector(384),
    match_count INT DEFAULT 6,
    p_document_ids UUID[] DEFAULT NULL,
    rrf_k INT DEFAULT 60,
    p_user_id UUID DEFAULT NULL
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
WITH effective_user AS (
    SELECT COALESCE(auth.uid(), p_user_id) AS uid
),
vector_matches AS (
    SELECT
        c.id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding) AS rank_ix
    FROM public.chunks c, effective_user eu
    WHERE eu.uid IS NOT NULL
      AND c.user_id = eu.uid
      AND c.embedding IS NOT NULL
      AND (p_document_ids IS NULL OR c.document_id = ANY(p_document_ids))
    ORDER BY c.embedding <=> query_embedding
    LIMIT GREATEST(match_count * 4, 20)
),
keyword_matches AS (
    SELECT
        c.id,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text)) DESC) AS rank_ix
    FROM public.chunks c, effective_user eu
    WHERE eu.uid IS NOT NULL
      AND c.user_id = eu.uid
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
JOIN effective_user eu ON TRUE
WHERE eu.uid IS NOT NULL AND c.user_id = eu.uid
ORDER BY f.rrf_score DESC
LIMIT match_count;
$$;

DROP FUNCTION IF EXISTS public.match_memories(vector, INT, TEXT);
CREATE OR REPLACE FUNCTION public.match_memories(
    query_embedding vector(384),
    match_count INT DEFAULT 5,
    p_memory_type TEXT DEFAULT NULL,
    p_user_id UUID DEFAULT NULL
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
WHERE COALESCE(auth.uid(), p_user_id) IS NOT NULL
  AND m.user_id = COALESCE(auth.uid(), p_user_id)
  AND m.embedding IS NOT NULL
  AND (p_memory_type IS NULL OR m.memory_type = p_memory_type)
ORDER BY m.embedding <=> query_embedding
LIMIT match_count;
$$;
