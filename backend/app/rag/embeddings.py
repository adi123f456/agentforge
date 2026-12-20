"""Deterministic 384-dimensional text embeddings with optional remote endpoint hook.

By default, this module generates normalized 384-dim dense vectors locally using
signed feature hashing over word unigrams, word bigrams, and character n-grams
weighted by sublinear term frequency. This guarantees zero heavy dependencies,
strict determinism, and offline/free-tier operation matching the `vector(384)`
pgvector schema in `supabase/migrations/001_initial_schema.sql`.

When `EMBEDDING_API_URL` is configured in the environment (OpenAI-compatible
`/v1/embeddings` API), `embed_texts()` calls the remote endpoint over async
`httpx` and validates/normalizes the returned vector dimension to
`settings.EMBEDDING_DIM`.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter

import httpx

from app.core.config import get_settings

_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
        "they",
        "them",
        "their",
        "there",
        "been",
        "being",
        "but",
        "can",
        "could",
        "did",
        "do",
        "does",
        "had",
        "have",
        "how",
        "i",
        "if",
        "into",
        "me",
        "my",
        "not",
        "no",
        "our",
        "out",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "then",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "would",
        "you",
        "your",
    }
)


class EmbeddingError(RuntimeError):
    """Raised when an external embedding endpoint returns an invalid response."""


def tokenize_text(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenizer with optional stopword removal."""
    tokens = _WORD_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return tokens


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically map a string feature to `(bucket_index, sign)`."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "big", signed=False)
    bucket = raw % dim
    sign = 1.0 if ((raw >> 32) & 1) == 0 else -1.0
    return bucket, sign


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [round(v / norm, 8) for v in vec]


def _fit_dimension(vec: list[float], target_dim: int) -> list[float]:
    """Fit an embedding vector to `target_dim` via slicing or zero-padding."""
    if len(vec) == target_dim:
        return _l2_normalize(vec)
    if len(vec) > target_dim:
        return _l2_normalize(vec[:target_dim])
    return _l2_normalize(vec + [0.0] * (target_dim - len(vec)))


def local_hash_embedding(text: str, dim: int | None = None) -> list[float]:
    """Compute a deterministic L2-normalized local hash/n-gram TF embedding.

    Combines:
    - Word unigrams (weight 2.0 for content words, 0.25 for stopwords)
    - Word bigrams (weight 1.4)
    - Character 3-grams and 4-grams within content tokens (weight 0.5 / 0.4)
    """
    target_dim = dim if dim is not None else get_settings().EMBEDDING_DIM
    if target_dim <= 0:
        raise ValueError("Embedding dimension must be positive.")

    vec = [0.0] * target_dim
    tokens = tokenize_text(text)
    if not tokens:
        return vec

    features: Counter[tuple[str, float]] = Counter()
    weights: dict[str, float] = {}

    def _add(feat: str, base_weight: float) -> None:
        features[(feat, base_weight)] += 1
        weights[feat] = base_weight

    for tok in tokens:
        if tok in _STOPWORDS:
            _add(f"u:{tok}", 0.25)
        else:
            _add(f"u:{tok}", 2.0)
            padded = f"<{tok}>"
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    _add(f"c3:{padded[i : i + 3]}", 0.5)
            if len(padded) >= 4:
                for i in range(len(padded) - 3):
                    _add(f"c4:{padded[i : i + 4]}", 0.4)

    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        if a not in _STOPWORDS or b not in _STOPWORDS:
            _add(f"b:{a}_{b}", 1.4)

    for (feat, _), count in features.items():
        tf = 1.0 + math.log(count)
        bucket, sign = _hash_feature(feat, target_dim)
        vec[bucket] += sign * tf * weights[feat]

    return _l2_normalize(vec)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _get_remote_embedding_config() -> tuple[str, str, str]:
    """Read optional external embedding endpoint settings from environment."""
    url = os.getenv("EMBEDDING_API_URL", "").strip().rstrip("/")
    api_key = os.getenv("EMBEDDING_API_KEY", "").strip()
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
    return url, api_key, model


async def _fetch_remote_embeddings(
    texts: list[str],
    *,
    api_url: str,
    api_key: str,
    model: str,
    target_dim: int,
    timeout: float = 20.0,
) -> list[list[float]]:
    """Call an OpenAI-compatible embeddings endpoint via async `httpx`."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, object] = {"input": texts, "model": model}
    endpoint = api_url if api_url.endswith("/embeddings") else f"{api_url}/embeddings"

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise EmbeddingError(f"Embedding endpoint unreachable: {exc}") from exc

    if response.status_code >= 400:
        raise EmbeddingError(
            f"Embedding endpoint returned HTTP {response.status_code}: {response.text[:240]}"
        )

    body = response.json()
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        raise EmbeddingError("Embedding endpoint returned unexpected payload structure.")

    ordered = sorted(data, key=lambda item: item.get("index", 0))
    vectors: list[list[float]] = []
    for item in ordered:
        raw_vec = item.get("embedding")
        if not isinstance(raw_vec, list) or not raw_vec:
            raise EmbeddingError("Embedding entry missing numeric vector.")
        vectors.append(_fit_dimension([float(x) for x in raw_vec], target_dim))
    return vectors


async def embed_texts(
    texts: list[str],
    *,
    dim: int | None = None,
    allow_remote: bool = True,
) -> list[list[float]]:
    """Generate normalized embeddings for a batch of texts.

    Uses the configured remote embedding endpoint when `EMBEDDING_API_URL` is set
    and `allow_remote=True`; otherwise computes deterministic local 384-dim
    hash/n-gram embeddings.
    """
    if not texts:
        return []
    target_dim = dim if dim is not None else get_settings().EMBEDDING_DIM
    if allow_remote:
        api_url, api_key, model = _get_remote_embedding_config()
        if api_url:
            return await _fetch_remote_embeddings(
                texts,
                api_url=api_url,
                api_key=api_key,
                model=model,
                target_dim=target_dim,
            )
    return [local_hash_embedding(text, dim=target_dim) for text in texts]


async def embed_text(
    text: str,
    *,
    dim: int | None = None,
    allow_remote: bool = True,
) -> list[float]:
    """Generate a single normalized embedding vector."""
    vectors = await embed_texts([text], dim=dim, allow_remote=allow_remote)
    return vectors[0]
