"""Document parsing, validation, sliding-window chunking, and ingestion service.

Supports PDF (`pypdf` preserving true 1-based page numbers), TXT, and Markdown
(`.md`) files. Validates file extensions, MIME types, sizes, and sanitizes
filenames against path traversal. Splits extracted pages using a sliding
character window preserving `page_number`, `char_start`, and `char_end` offsets,
scans every chunk with `security.scan_text()`, embeds chunks via
`embeddings.embed_texts()`, and persists `documents` and `chunks` via `get_db()`.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from pypdf import PdfReader

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import DocumentChunk, DocumentResponse, new_id
from app.rag.embeddings import embed_texts
from app.rag.security import scan_text

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB free-tier safe default
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}

ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "application/octet-stream",
    }
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class IngestionError(ValueError):
    """Raised when an uploaded file fails validation or cannot be parsed."""

    def __init__(self, message: str, *, code: str = "invalid_document") -> None:
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class ParsedPage:
    """Extracted text content for a single logical document page."""

    page_number: int
    text: str


@dataclass(slots=True)
class TextChunkDraft:
    """Intermediate chunk preserving source page and character offsets."""

    chunk_index: int
    page_number: int
    char_start: int
    char_end: int
    content: str


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory traversal segments and unsafe characters from a filename."""
    if not raw_filename:
        raise IngestionError("Filename is required.", code="missing_filename")

    # Strip both POSIX and Windows directory components
    base = PureWindowsPath(PurePosixPath(raw_filename).name).name
    base = _CONTROL_CHAR_RE.sub("", base).strip()
    base = _SAFE_NAME_RE.sub("_", base)
    base = re.sub(r"\s+", " ", base).strip(" ._")

    if not base:
        raise IngestionError("Filename contains no valid characters.", code="invalid_filename")

    if len(base) > 180:
        stem, dot, ext = base.rpartition(".")
        if dot and len(ext) <= 10:
            base = f"{stem[: 180 - len(ext) - 1]}.{ext}"
        else:
            base = base[:180]
    return base


def validate_upload(
    *,
    filename: str | None,
    content: bytes,
    content_type: str | None = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> tuple[str, str, str]:
    """Validate uploaded filename, extension, MIME type, and payload size.

    Returns `(safe_filename, extension, canonical_mime_type)`.
    """
    safe_name = sanitize_filename(filename)
    ext = PurePosixPath(safe_name.lower()).suffix
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise IngestionError(
            f"Unsupported file type {ext or '(none)'!r}. Allowed extensions: {allowed}.",
            code="unsupported_file_type",
        )

    if content_type:
        normalized_mime = content_type.split(";", 1)[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES:
            raise IngestionError(
                f"Unsupported MIME type {normalized_mime!r}.",
                code="unsupported_mime_type",
            )

    if not content:
        raise IngestionError("Uploaded file is empty.", code="empty_file")

    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise IngestionError(
            f"File exceeds maximum allowed size of {max_mb:.1f} MB.",
            code="file_too_large",
        )

    canonical_mime = ALLOWED_EXTENSIONS[ext]
    return safe_name, ext, canonical_mime


def _decode_text_bytes(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def parse_document_pages(content: bytes, ext: str) -> list[ParsedPage]:
    """Extract ordered `ParsedPage` entries from PDF, TXT, or Markdown bytes."""
    normalized_ext = ext.lower()
    if normalized_ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise IngestionError(f"Failed to parse PDF file: {exc}", code="pdf_parse_error") from exc

        pages: list[ParsedPage] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:
                raise IngestionError(
                    f"Failed to extract text from PDF page {index}: {exc}",
                    code="pdf_extract_error",
                ) from exc
            if text:
                pages.append(ParsedPage(page_number=index, text=text))
        if not pages:
            raise IngestionError(
                "PDF contains no extractable text content.",
                code="empty_document_text",
            )
        return pages

    if normalized_ext in {".txt", ".md"}:
        raw_text = _decode_text_bytes(content)
        segments = raw_text.split("\f")
        pages = [
            ParsedPage(page_number=index, text=seg.strip())
            for index, seg in enumerate(segments, start=1)
            if seg.strip()
        ]
        if not pages:
            raise IngestionError(
                "Text document contains no readable content.",
                code="empty_document_text",
            )
        return pages

    raise IngestionError(f"Unsupported extension: {normalized_ext!r}.", code="unsupported_file_type")


def chunk_pages(
    pages: list[ParsedPage],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunkDraft]:
    """Split pages using a sliding character window preserving page and offsets.

    Each chunk stays strictly within its source page so every citation maps to
    an exact `page_number` and `[char_start, char_end)` slice of that page.
    """
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    drafts: list[TextChunkDraft] = []
    chunk_index = 0

    for page in pages:
        text = page.text
        length = len(text)
        if length == 0:
            continue

        start = 0
        while start < length:
            raw_end = min(start + chunk_size, length)
            end = raw_end

            if raw_end < length:
                # Prefer breaking at a paragraph, sentence, or whitespace boundary
                window_min = start + int(chunk_size * 0.6)
                for sep in ("\n\n", "\n", ". ", " "):
                    pos = text.rfind(sep, window_min, raw_end)
                    if pos != -1:
                        end = pos + (1 if sep == ". " else 0)
                        break

            # Trim leading/trailing whitespace while keeping exact offsets
            slice_start = start
            slice_end = end
            while slice_start < slice_end and text[slice_start].isspace():
                slice_start += 1
            while slice_end > slice_start and text[slice_end - 1].isspace():
                slice_end -= 1

            chunk_text = text[slice_start:slice_end]
            if chunk_text:
                drafts.append(
                    TextChunkDraft(
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        char_start=slice_start,
                        char_end=slice_end,
                        content=chunk_text,
                    )
                )
                chunk_index += 1

            if raw_end >= length:
                break

            next_start = max(end - chunk_overlap, start + 1)
            start = next_start

    return drafts


def row_to_document_response(row: dict[str, Any]) -> DocumentResponse:
    """Convert a database document row into a `DocumentResponse` contract model."""
    meta = dict(row.get("metadata") or {})
    chunk_count = row.get("chunk_count")
    if chunk_count is None:
        chunk_count = meta.get("chunk_count", 0)
    return DocumentResponse(
        id=str(row["id"]),
        user_id=str(row["user_id"]),
        filename=str(row["filename"]),
        mime_type=str(row.get("mime_type") or "application/pdf"),
        file_size=int(row.get("file_size") or 0),
        page_count=int(row.get("page_count") or 0),
        status=row.get("status") or "ready",
        chunk_count=int(chunk_count),
        metadata=meta,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def row_to_document_chunk(row: dict[str, Any], *, fallback_user_id: str = "") -> DocumentChunk:
    """Convert a database chunk row into a `DocumentChunk` contract model."""
    return DocumentChunk(
        id=str(row["id"]),
        user_id=str(row.get("user_id") or fallback_user_id),
        document_id=str(row["document_id"]),
        chunk_index=int(row.get("chunk_index") or 0),
        page_number=int(row.get("page_number") or 1),
        content=str(row.get("content") or ""),
        score=float(row["score"]) if row.get("score") is not None else None,
        embedding=row.get("embedding") if isinstance(row.get("embedding"), list) else None,
        metadata=dict(row.get("metadata") or {}),
    )


async def ingest_document(
    *,
    user_id: str,
    filename: str | None,
    content: bytes,
    content_type: str | None = None,
    db: DatabaseBackend | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> DocumentResponse:
    """Validate, parse, chunk, scan, embed, and persist a document for `user_id`."""
    store = db or get_db()
    safe_name, ext, canonical_mime = validate_upload(
        filename=filename,
        content=content,
        content_type=content_type,
    )
    pages = parse_document_pages(content, ext)
    drafts = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not drafts:
        raise IngestionError("No indexable text chunks could be created.", code="no_chunks")

    page_count = max(page.page_number for page in pages)
    doc_id = new_id()
    doc_row = await store.insert(
        "documents",
        user_id,
        {
            "id": doc_id,
            "filename": safe_name,
            "mime_type": canonical_mime,
            "file_size": len(content),
            "page_count": page_count,
            "status": "processing",
            "metadata": {
                "extension": ext,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "chunk_count": 0,
                "injection_flagged": False,
                "flagged_chunk_count": 0,
            },
        },
    )

    try:
        embeddings = await embed_texts([draft.content for draft in drafts])
        flagged_chunks = 0
        injection_categories: set[str] = set()

        for draft, embedding in zip(drafts, embeddings):
            scan = scan_text(draft.content)
            if scan.is_flagged:
                flagged_chunks += 1
                injection_categories.update(scan.categories)

            await store.insert(
                "chunks",
                user_id,
                {
                    "id": new_id(),
                    "document_id": doc_id,
                    "chunk_index": draft.chunk_index,
                    "page_number": draft.page_number,
                    "content": draft.content,
                    "embedding": embedding,
                    "metadata": {
                        "filename": safe_name,
                        "char_start": draft.char_start,
                        "char_end": draft.char_end,
                        "injection_flagged": scan.is_flagged,
                        "injection_risk_score": scan.risk_score,
                        "injection_findings": scan.findings,
                    },
                },
            )

        updated_meta = dict(doc_row.get("metadata") or {})
        updated_meta.update(
            {
                "chunk_count": len(drafts),
                "injection_flagged": flagged_chunks > 0,
                "flagged_chunk_count": flagged_chunks,
                "injection_categories": sorted(injection_categories),
            }
        )
        updated = await store.update(
            "documents",
            user_id,
            doc_id,
            {
                "status": "ready",
                "metadata": updated_meta,
            },
        )
        return row_to_document_response(updated or doc_row)
    except Exception as exc:
        fail_meta = dict(doc_row.get("metadata") or {})
        fail_meta["error"] = str(exc)
        await store.update(
            "documents",
            user_id,
            doc_id,
            {"status": "failed", "metadata": fail_meta},
        )
        raise


async def list_documents(
    *,
    user_id: str,
    limit: int = 20,
    offset: int = 0,
    db: DatabaseBackend | None = None,
) -> tuple[list[DocumentResponse], int]:
    """List documents owned by `user_id` with total count for pagination."""
    store = db or get_db()
    all_rows = await store.list(
        "documents",
        user_id,
        limit=10000,
        offset=0,
        order_by="created_at",
        descending=True,
    )
    total = len(all_rows)
    sliced = all_rows[offset : offset + limit]
    return [row_to_document_response(row) for row in sliced], total


async def get_document(
    *,
    user_id: str,
    document_id: str,
    db: DatabaseBackend | None = None,
) -> DocumentResponse | None:
    """Fetch a single document owned by `user_id`, or return `None`."""
    store = db or get_db()
    row = await store.get("documents", user_id, document_id)
    if row is None:
        return None
    return row_to_document_response(row)


async def delete_document(
    *,
    user_id: str,
    document_id: str,
    db: DatabaseBackend | None = None,
) -> bool:
    """Delete a document and its chunks owned by `user_id`.

    Explicitly deletes associated chunks so both `InMemoryDatabase` and
    `SupabaseDatabase` maintain consistent cleanup semantics.
    """
    store = db or get_db()
    existing = await store.get("documents", user_id, document_id)
    if existing is None:
        return False

    chunk_rows = await store.list(
        "chunks",
        user_id,
        filters={"document_id": document_id},
        limit=10000,
        offset=0,
    )
    for chunk_row in chunk_rows:
        await store.delete("chunks", user_id, str(chunk_row["id"]))

    return await store.delete("documents", user_id, document_id)


async def list_document_chunks(
    *,
    user_id: str,
    document_id: str,
    limit: int = 20,
    offset: int = 0,
    db: DatabaseBackend | None = None,
) -> tuple[list[DocumentChunk], int] | None:
    """List ordered chunks for a document owned by `user_id`, or `None` if missing."""
    store = db or get_db()
    doc = await store.get("documents", user_id, document_id)
    if doc is None:
        return None

    all_rows = await store.list(
        "chunks",
        user_id,
        filters={"document_id": document_id},
        limit=10000,
        offset=0,
        order_by="chunk_index",
        descending=False,
    )
    total = len(all_rows)
    sliced = all_rows[offset : offset + limit]
    return [row_to_document_chunk(row, fallback_user_id=user_id) for row in sliced], total
