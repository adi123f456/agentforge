"""AgentForge RAG domain package.

Provides document ingestion (PDF/TXT/MD), deterministic 384-dim embeddings with
optional remote endpoint hook, prompt-injection security guards, hybrid vector +
BM25/RRF retrieval with reranking, grounding verification, the end-to-end RAG
agent pipeline, and the FastAPI `router` mounted at `/api/rag`.
"""

from app.rag.agent import NOT_FOUND_MESSAGE, run_rag_query
from app.rag.embeddings import embed_text, embed_texts, local_hash_embedding
from app.rag.grounding import verify_grounding, verify_grounding_deterministic
from app.rag.ingestion import (
    IngestionError,
    chunk_pages,
    delete_document,
    get_document,
    ingest_document,
    list_document_chunks,
    list_documents,
    sanitize_filename,
)
from app.rag.retrieval import (
    reciprocal_rank_fusion,
    rerank_chunks,
    retrieve_hybrid,
    search_keywords,
    search_vectors,
)
from app.rag.router import router
from app.rag.security import delimit_untrusted_context, sanitize_untrusted_text, scan_text

__all__ = [
    "NOT_FOUND_MESSAGE",
    "IngestionError",
    "chunk_pages",
    "delete_document",
    "delimit_untrusted_context",
    "embed_text",
    "embed_texts",
    "get_document",
    "ingest_document",
    "list_document_chunks",
    "list_documents",
    "local_hash_embedding",
    "reciprocal_rank_fusion",
    "rerank_chunks",
    "retrieve_hybrid",
    "router",
    "run_rag_query",
    "sanitize_filename",
    "sanitize_untrusted_text",
    "scan_text",
    "search_keywords",
    "search_vectors",
    "verify_grounding",
    "verify_grounding_deterministic",
]
