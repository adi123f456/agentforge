"""FastAPI router exposing all Stage 1 RAG endpoints under `/api/rag`.

Implements the contract defined in `docs/API.md`:
- `POST /api/rag/documents`: multipart file upload (PDF/TXT/MD) -> `DocumentResponse`
- `GET /api/rag/documents`: paginated user document list
- `GET /api/rag/documents/{document_id}`: single user document metadata
- `DELETE /api/rag/documents/{document_id}`: delete document & chunks (204)
- `GET /api/rag/documents/{document_id}/chunks`: paginated chunk list
- `POST /api/rag/query`: hybrid retrieve + rerank + grounded answer + citations

Every endpoint requires an authenticated user via `Depends(get_current_user)`
and strictly scopes all reads, queries, and mutations by `user.id`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status

from app.core.auth import get_current_user
from app.core.schemas import (
    DocumentChunk,
    DocumentResponse,
    PaginatedResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    UserProfile,
)
from app.rag.agent import run_rag_query
from app.rag.ingestion import (
    IngestionError,
    delete_document,
    get_document,
    ingest_document,
    list_document_chunks,
    list_documents,
)

router = APIRouter(prefix="/api/rag", tags=["rag"])


def _api_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "details": {}},
    )


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    user: UserProfile = Depends(get_current_user),
) -> DocumentResponse:
    """Upload, parse, chunk, scan, embed, and store a PDF, TXT, or Markdown file."""
    try:
        raw_bytes = await file.read()
        return await ingest_document(
            user_id=user.id,
            filename=file.filename,
            content=raw_bytes,
            content_type=file.content_type,
        )
    except IngestionError as exc:
        http_status = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if exc.code == "file_too_large"
            else status.HTTP_400_BAD_REQUEST
        )
        raise _api_error(http_status, exc.code, str(exc)) from exc
    finally:
        await file.close()


@router.get(
    "/documents",
    response_model=PaginatedResponse[DocumentResponse],
)
async def get_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: UserProfile = Depends(get_current_user),
) -> PaginatedResponse[DocumentResponse]:
    """List documents owned by the authenticated user."""
    items, total = await list_documents(user_id=user.id, limit=limit, offset=offset)
    return PaginatedResponse[DocumentResponse](
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
)
async def get_document_by_id(
    document_id: str,
    user: UserProfile = Depends(get_current_user),
) -> DocumentResponse:
    """Fetch metadata for a single document owned by the authenticated user."""
    doc = await get_document(user_id=user.id, document_id=document_id)
    if doc is None:
        raise _api_error(status.HTTP_404_NOT_FOUND, "not_found", "Document not found.")
    return doc


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def remove_document(
    document_id: str,
    user: UserProfile = Depends(get_current_user),
) -> Response:
    """Delete a document and all of its indexed chunks."""
    deleted = await delete_document(user_id=user.id, document_id=document_id)
    if not deleted:
        raise _api_error(status.HTTP_404_NOT_FOUND, "not_found", "Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=PaginatedResponse[DocumentChunk],
)
async def get_document_chunks(
    document_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: UserProfile = Depends(get_current_user),
) -> PaginatedResponse[DocumentChunk]:
    """List paginated chunks belonging to a document owned by the authenticated user."""
    result = await list_document_chunks(
        user_id=user.id,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )
    if result is None:
        raise _api_error(status.HTTP_404_NOT_FOUND, "not_found", "Document not found.")
    items, total = result
    return PaginatedResponse[DocumentChunk](
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/query",
    response_model=RAGQueryResponse,
)
async def query_documents(
    payload: RAGQueryRequest,
    user: UserProfile = Depends(get_current_user),
) -> RAGQueryResponse:
    """Run guarded hybrid retrieval, reranking, grounded synthesis, and citations."""
    return await run_rag_query(payload, user_id=user.id)
