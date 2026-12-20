"""Hybrid retrieval combining vector search, BM25-style keyword scoring, RRF, and reranking.

Implements a two-stage retrieval pipeline:
1. Candidate generation:
   - Semantic vector cosine similarity (`search_vectors` -> `db.vector_search`)
   - Lexical/BM25-style term scoring (`search_keywords` -> `db.keyword_search`)
   - Fused via Reciprocal Rank Fusion (`reciprocal_rank_fusion`). On Supabase,
     candidate fusion delegates to `db.hybrid_search()` (`match_chunks_hybrid`
     RPC using pgvector HNSW + `tsv` GIN index).
2. Lightweight reranking (`rerank_chunks`):
   - Fuses normalized RRF score, cosine semantic similarity, query content-term
     coverage, and exact bigram/phrase overlap to produce a calibrated final
     relevance score stored on `DocumentChunk.score`.
"""

from __future__ import annotations

import asyncio
import copy
import math
from collections import Counter
from typing import Any

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import DocumentChunk
from app.rag.embeddings import cosine_similarity, embed_text, local_hash_embedding, tokenize_text
from app.rag.ingestion import row_to_document_chunk

DEFAULT_RRF_K = 60


def compute_bm25_score(
    query_tokens: list[str],
    content: str,
    *,
    avg_doc_len: float = 120.0,
    idf_map: dict[str, float] | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute a lightweight BM25-style lexical relevance score for a single chunk."""
    if not query_tokens or not content:
        return 0.0
    doc_tokens = tokenize_text(content, remove_stopwords=True) or tokenize_text(content)
    if not doc_tokens:
        return 0.0

    doc_len = len(doc_tokens)
    freqs = Counter(doc_tokens)
    unique_query = set(query_tokens)
    norm_factor = k1 * (1.0 - b + b * (doc_len / max(avg_doc_len, 1.0)))

    score = 0.0
    for tok in unique_query:
        tf = freqs.get(tok, 0)
        if tf <= 0:
            continue
        idf = idf_map.get(tok, 1.0) if idf_map else 1.0
        score += idf * ((tf * (k1 + 1.0)) / (tf + norm_factor))
    return score


def _build_idf_map(query_tokens: list[str], docs: list[str]) -> dict[str, float]:
    """Compute smoothed BM25 IDF weights across a candidate document set."""
    total_docs = max(len(docs), 1)
    doc_token_sets = [set(tokenize_text(d, remove_stopwords=True) or tokenize_text(d)) for d in docs]
    idf: dict[str, float] = {}
    for tok in set(query_tokens):
        df = sum(1 for token_set in doc_token_sets if tok in token_set)
        idf[tok] = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
    return idf


async def search_vectors(
    db: DatabaseBackend,
    user_id: str,
    query_embedding: list[float],
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run user-scoped cosine similarity search against `chunks.embedding`."""
    rows = await db.vector_search(
        "chunks",
        user_id,
        query_embedding,
        top_k=top_k,
        filters=filters,
        embedding_field="embedding",
    )
    enriched: list[dict[str, Any]] = []
    for row in rows:
        item = copy.deepcopy(row)
        item["vector_score"] = float(row.get("score") or 0.0)
        enriched.append(item)
    return enriched


async def search_keywords(
    db: DatabaseBackend,
    user_id: str,
    query: str,
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run user-scoped lexical search and re-score candidates with BM25."""
    rows = await db.keyword_search(
        "chunks",
        user_id,
        query,
        top_k=top_k,
        filters=filters,
        text_field="content",
    )
    if not rows:
        return []

    query_tokens = tokenize_text(query, remove_stopwords=True) or tokenize_text(query)
    if not query_tokens:
        return rows

    contents = [str(r.get("content") or "") for r in rows]
    avg_len = sum(len(tokenize_text(c, remove_stopwords=True) or tokenize_text(c)) for c in contents) / max(
        len(contents), 1
    )
    idf_map = _build_idf_map(query_tokens, contents)

    scored: list[dict[str, Any]] = []
    for row in rows:
        item = copy.deepcopy(row)
        bm25 = compute_bm25_score(
            query_tokens,
            str(row.get("content") or ""),
            avg_doc_len=avg_len,
            idf_map=idf_map,
        )
        raw_kw = float(row.get("score") or 0.0)
        item["keyword_score"] = round(bm25 if bm25 > 0.0 else raw_kw, 6)
        item["score"] = item["keyword_score"]
        scored.append(item)

    scored.sort(key=lambda r: float(r.get("keyword_score") or 0.0), reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion (RRF).

    Score contribution from list `l` at 1-based rank `r` is `1 / (rrf_k + r)`.
    Preserves per-channel score diagnostics (`vector_score`, `keyword_score`,
    and `rrf_score`) on each merged candidate dict.
    """
    fused_scores: dict[str, float] = {}
    merged: dict[str, dict[str, Any]] = {}

    for candidates in ranked_lists:
        for rank, row in enumerate(candidates, start=1):
            rec_id = str(row["id"])
            fused_scores[rec_id] = fused_scores.get(rec_id, 0.0) + 1.0 / (rrf_k + rank)
            if rec_id not in merged:
                merged[rec_id] = copy.deepcopy(row)
            else:
                if "vector_score" in row:
                    merged[rec_id]["vector_score"] = row["vector_score"]
                if "keyword_score" in row:
                    merged[rec_id]["keyword_score"] = row["keyword_score"]
                if row.get("embedding") and not merged[rec_id].get("embedding"):
                    merged[rec_id]["embedding"] = row["embedding"]

    ordered = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)
    if top_k is not None:
        ordered = ordered[:top_k]

    results: list[dict[str, Any]] = []
    for rec_id, rrf_score in ordered:
        entry = merged[rec_id]
        entry["rrf_score"] = round(rrf_score, 6)
        entry["score"] = entry["rrf_score"]
        results.append(entry)
    return results


def _term_coverage_and_phrase_bonus(query: str, content: str) -> tuple[float, float]:
    """Return `(content_term_coverage, bigram_phrase_bonus)` in `[0.0, 1.0]`."""
    query_content = tokenize_text(query, remove_stopwords=True) or tokenize_text(query)
    if not query_content:
        return 0.0, 0.0

    doc_tokens = tokenize_text(content, remove_stopwords=True) or tokenize_text(content)
    if not doc_tokens:
        return 0.0, 0.0

    doc_set = set(doc_tokens)
    hits = sum(1 for tok in set(query_content) if tok in doc_set)
    coverage = hits / len(set(query_content))

    phrase_bonus = 0.0
    if len(query_content) >= 2:
        q_bigrams = {(query_content[i], query_content[i + 1]) for i in range(len(query_content) - 1)}
        d_bigrams = {(doc_tokens[i], doc_tokens[i + 1]) for i in range(len(doc_tokens) - 1)}
        if q_bigrams:
            phrase_bonus = len(q_bigrams & d_bigrams) / len(q_bigrams)
    elif query_content[0] in content.lower():
        phrase_bonus = 1.0

    return round(coverage, 6), round(phrase_bonus, 6)


def rerank_chunks(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    query_embedding: list[float] | None = None,
    top_k: int = 5,
) -> list[DocumentChunk]:
    """Rerank fused candidates by term coverage, phrase match, semantic score, and RRF."""
    if not candidates:
        return []

    max_rrf = max(float(c.get("rrf_score") or c.get("score") or 0.0) for c in candidates)
    q_emb = query_embedding if query_embedding is not None else local_hash_embedding(query)

    reranked_pairs: list[tuple[float, DocumentChunk]] = []
    for row in candidates:
        content = str(row.get("content") or "")
        raw_rrf = float(row.get("rrf_score") or row.get("score") or 0.0)
        norm_rrf = (raw_rrf / max_rrf) if max_rrf > 0.0 else 0.0

        vec_score = row.get("vector_score")
        if vec_score is None:
            emb = row.get("embedding")
            if isinstance(emb, list) and len(emb) == len(q_emb):
                vec_score = cosine_similarity(q_emb, emb)
            else:
                vec_score = cosine_similarity(q_emb, local_hash_embedding(content, dim=len(q_emb)))
        vec_score_f = max(0.0, min(1.0, float(vec_score)))

        coverage, phrase_bonus = _term_coverage_and_phrase_bonus(query, content)
        lexical_signal = 0.78 * coverage + 0.22 * phrase_bonus

        # Weighted fusion favoring both semantic and exact lexical grounding
        final_score = 0.40 * lexical_signal + 0.35 * vec_score_f + 0.25 * norm_rrf
        final_score = round(max(0.0, min(1.0, final_score)), 6)

        chunk = row_to_document_chunk(row)
        chunk.score = final_score
        chunk.metadata = {
            **chunk.metadata,
            "vector_score": round(vec_score_f, 6),
            "keyword_score": round(float(row.get("keyword_score") or 0.0), 6),
            "rrf_score": round(raw_rrf, 6),
            "term_coverage": coverage,
            "phrase_bonus": phrase_bonus,
            "rerank_score": final_score,
        }
        reranked_pairs.append((final_score, chunk))

    reranked_pairs.sort(
        key=lambda pair: (pair[0], pair[1].metadata.get("vector_score", 0.0)),
        reverse=True,
    )
    return [chunk for _, chunk in reranked_pairs[:top_k]]


async def _enrich_filenames(
    db: DatabaseBackend,
    user_id: str,
    chunks: list[DocumentChunk],
) -> None:
    """Populate missing `metadata['filename']` values from owned document records."""
    missing_doc_ids = {
        chunk.document_id for chunk in chunks if not chunk.metadata.get("filename")
    }
    if not missing_doc_ids:
        return

    filename_map: dict[str, str] = {}
    for doc_id in missing_doc_ids:
        doc = await db.get("documents", user_id, doc_id)
        if doc and doc.get("filename"):
            filename_map[doc_id] = str(doc["filename"])

    for chunk in chunks:
        if not chunk.metadata.get("filename") and chunk.document_id in filename_map:
            chunk.metadata["filename"] = filename_map[chunk.document_id]


async def retrieve_hybrid(
    *,
    query: str,
    user_id: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
    db: DatabaseBackend | None = None,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[DocumentChunk]:
    """Execute full hybrid retrieval + RRF fusion + reranking for a user query."""
    store = db or get_db()
    filters: dict[str, Any] | None = None
    if document_ids:
        filters = {"document_id": list(document_ids)}

    query_embedding = await embed_text(query)
    fetch_k = max(top_k * 4, 20)

    if store.name == "supabase":
        fused = await store.hybrid_search(
            "chunks",
            user_id,
            query,
            query_embedding,
            top_k=fetch_k,
            filters=filters,
            rrf_k=rrf_k,
        )
        for row in fused:
            row["rrf_score"] = float(row.get("score") or 0.0)
    else:
        vec_hits, kw_hits = await asyncio.gather(
            search_vectors(store, user_id, query_embedding, top_k=fetch_k, filters=filters),
            search_keywords(store, user_id, query, top_k=fetch_k, filters=filters),
        )
        fused = reciprocal_rank_fusion([vec_hits, kw_hits], rrf_k=rrf_k, top_k=fetch_k)

    if not fused:
        return []

    reranked = rerank_chunks(query, fused, query_embedding=query_embedding, top_k=top_k)
    for chunk in reranked:
        if not chunk.user_id:
            chunk.user_id = user_id

    await _enrich_filenames(store, user_id, reranked)
    return reranked
