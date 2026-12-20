"""Unit tests for built-in JSON evaluation dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.schemas import EvalCase, EvalDataset
from app.evals.datasets import (
    DatasetNotFoundError,
    get_dataset,
    list_dataset_names,
    list_datasets,
    load_dataset_from_path,
    resolve_case_difficulty,
)


def test_list_datasets_loads_builtin_json_files() -> None:
    """Both built-in datasets load cleanly and conform to `EvalDataset`."""
    datasets = list_datasets()
    names = [ds.name for ds in datasets]
    assert "agentforge_core" in names
    assert "rag_grounding" in names
    assert len(datasets) >= 2
    for ds in datasets:
        assert isinstance(ds, EvalDataset)
        assert ds.description
        assert len(ds.cases) >= 5
        for case in ds.cases:
            assert case.input.strip()
            assert case.expected_output.strip()
            assert case.context is not None and case.context.strip()


def test_list_dataset_names_matches_list_datasets() -> None:
    """`list_dataset_names` returns sorted dataset identifiers."""
    assert list_dataset_names() == sorted(ds.name for ds in list_datasets())


def test_get_dataset_case_insensitive_and_not_found() -> None:
    """Lookup is case-insensitive and raises `DatasetNotFoundError` for unknown names."""
    ds = get_dataset("AgentForge_Core")
    assert ds.name == "agentforge_core"
    assert any(c.id == "core-01" for c in ds.cases)

    with pytest.raises(DatasetNotFoundError, match="not found"):
        get_dataset("does_not_exist")


def test_load_dataset_from_path_validates_schema(tmp_path: Path) -> None:
    """Invalid dataset JSON fails Pydantic validation."""
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(
        json.dumps(
            {
                "name": "custom_mini",
                "description": "Mini test dataset",
                "cases": [
                    {
                        "id": "m-1",
                        "input": "What is 2+2?",
                        "expected_output": "4",
                        "context": "Basic arithmetic states 2+2=4.",
                        "tags": ["math", "difficulty:easy"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_dataset_from_path(valid_path)
    assert loaded.name == "custom_mini"
    assert len(loaded.cases) == 1

    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps({"description": "missing name"}), encoding="utf-8")
    with pytest.raises(Exception):
        load_dataset_from_path(invalid_path)


def test_resolve_case_difficulty_from_tags() -> None:
    """Extracts difficulty level from explicit prefix or bare tag, defaulting to medium."""
    assert resolve_case_difficulty(EvalCase(input="q1", tags=["difficulty:easy"])) == "easy"
    assert resolve_case_difficulty(EvalCase(input="q2", tags=["hard", "rag"])) == "hard"
    assert resolve_case_difficulty(EvalCase(input="q3", tags=["rag"])) == "medium"
