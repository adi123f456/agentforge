"""Deterministic lightweight 384-dimensional text embeddings for AgentForge memory.

Computes normalized bag-of-ngrams embeddings using SHA-256 signed feature hashing
over word unigrams, word bigrams, and character 3-to-5-grams. This runs completely
offline with zero heavy ML dependencies, guarantees deterministic vectors across
processes and restarts, and outputs unit-length vectors directly compatible with
Postgres pgvector `vector(384)` HNSW cosine indexes.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections import Counter

from app.core.config import get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Weighted n-gram channels keep semantic overlap crisp across short memory notes
# and longer conversation summaries without requiring external model downloads.
_UNIGRAM_WEIGHT = 1.0
_BIGRAM_WEIGHT = 0.85
_CHAR_NGRAM_WEIGHT = 0.35


def _default_dim() -> int:
    return get_settings().EMBEDDING_DIM


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Map a string feature deterministically to `(bucket_index, sign)`."""
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    raw_index, sign_byte = struct.unpack_from("<IB", digest, 0)
    index = raw_index % dim
    sign = 1.0 if (sign_byte & 1) == 0 else -1.0
    return index, sign


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _extract_weighted_features(text: str) -> list[tuple[str, float]]:
    tokens = _tokenize(text)
    if not tokens:
        return []

    features: list[tuple[str, float]] = []

    token_counts = Counter(tokens)
    for token, count in token_counts.items():
        tf = 1.0 + math.log(count)
        features.append((f"u:{token}", _UNIGRAM_WEIGHT * tf))

    if len(tokens) >= 2:
        bigram_counts = Counter(
            f"{tokens[idx]}_{tokens[idx + 1]}" for idx in range(len(tokens) - 1)
        )
        for bigram, count in bigram_counts.items():
            tf = 1.0 + math.log(count)
            features.append((f"b:{bigram}", _BIGRAM_WEIGHT * tf))

    char_counts: Counter[str] = Counter()
    for token in tokens:
        if len(token) < 3:
            continue
        padded = f"<{token}>"
        max_n = min(5, len(padded))
        for n in range(3, max_n + 1):
            for idx in range(len(padded) - n + 1):
                char_counts[padded[idx : idx + n]] += 1
    for gram, count in char_counts.items():
        tf = 1.0 + math.log(count)
        features.append((f"c:{gram}", _CHAR_NGRAM_WEIGHT * tf))

    return features


def embed_text(text: str, dim: int | None = None) -> list[float]:
    """Generate a deterministic L2-normalized embedding vector for `text`.

    Args:
        text: Input string to embed. Blank or punctuation-only strings produce
            a zero vector of length `dim`.
        dim: Output dimensionality. Defaults to `Settings.EMBEDDING_DIM` (384).

    Returns:
        List of `dim` floats representing the unit-normalized embedding.
    """
    target_dim = dim if dim is not None else _default_dim()
    if target_dim <= 0:
        raise ValueError(f"Embedding dimension must be positive, got {target_dim}.")

    vector = [0.0] * target_dim
    cleaned = text.strip()
    if not cleaned:
        return vector

    for feature, weight in _extract_weighted_features(cleaned):
        idx, sign = _hash_feature(feature, target_dim)
        vector[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector

    return [round(v / norm, 6) for v in vector]


def embed_batch(texts: list[str], dim: int | None = None) -> list[list[float]]:
    """Embed a sequence of strings with consistent dimensionality."""
    target_dim = dim if dim is not None else _default_dim()
    return [embed_text(text, dim=target_dim) for text in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity in `[-1.0, 1.0]` between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))
