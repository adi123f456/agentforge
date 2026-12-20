"""Unit tests for deterministic 384-dim embeddings in `app.memory.embeddings`."""

from __future__ import annotations

import math

import pytest

from app.memory.embeddings import cosine_similarity, embed_batch, embed_text


def test_embed_text_is_deterministic_unit_vector_384() -> None:
    text = "AgentForge hybrid retrieval and human-in-the-loop memory"
    vec_a = embed_text(text)
    vec_b = embed_text(text)

    assert len(vec_a) == 384
    assert vec_a == vec_b

    norm = math.sqrt(sum(v * v for v in vec_a))
    assert norm == pytest.approx(1.0, abs=1e-4)


def test_embed_text_empty_and_invalid_dim() -> None:
    zero = embed_text("   ")
    assert len(zero) == 384
    assert all(v == 0.0 for v in zero)

    with pytest.raises(ValueError, match="positive"):
        embed_text("hello", dim=0)


def test_semantic_similarity_ranks_related_text_higher() -> None:
    query = embed_text("python fastapi async database queries")
    related = embed_text("async python API endpoint querying the database with fastapi")
    unrelated = embed_text("sourdough bread baking oven temperature flour hydration")

    sim_related = cosine_similarity(query, related)
    sim_unrelated = cosine_similarity(query, unrelated)

    assert sim_related > sim_unrelated
    assert sim_related > 0.25


def test_embed_batch_and_cosine_edge_cases() -> None:
    vectors = embed_batch(["alpha beta", "gamma delta"], dim=64)
    assert len(vectors) == 2
    assert all(len(v) == 64 for v in vectors)

    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
