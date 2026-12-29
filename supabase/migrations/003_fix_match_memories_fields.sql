-- Include user_id and created_at in match_memories so LongTermMemoryManager
-- defense-in-depth ownership check and recency boost work with Supabase RPC.

DROP FUNCTION IF EXISTS public.match_memories(vector, INT, TEXT, UUID);
CREATE OR REPLACE FUNCTION public.match_memories(
    query_embedding vector(384),
    match_count INT DEFAULT 5,
    p_memory_type TEXT DEFAULT NULL,
    p_user_id UUID DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    user_id UUID,
    conversation_id UUID,
    memory_type TEXT,
    content TEXT,
    importance DOUBLE PRECISION,
    metadata JSONB,
    created_at TIMESTAMPTZ,
    similarity DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
SELECT
    m.id,
    m.user_id,
    m.conversation_id,
    m.memory_type,
    m.content,
    m.importance,
    m.metadata,
    m.created_at,
    (1 - (m.embedding <=> query_embedding))::DOUBLE PRECISION AS similarity
FROM public.memories m
WHERE COALESCE(auth.uid(), p_user_id) IS NOT NULL
  AND m.user_id = COALESCE(auth.uid(), p_user_id)
  AND m.embedding IS NOT NULL
  AND (p_memory_type IS NULL OR m.memory_type = p_memory_type)
ORDER BY m.embedding <=> query_embedding
LIMIT match_count;
$$;
