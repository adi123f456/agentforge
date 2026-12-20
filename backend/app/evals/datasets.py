"""Built-in JSON evaluation dataset loader and Pydantic validator.

Loads named `EvalDataset` JSON files shipped under `app/evals/datasets/`,
validates every case with Pydantic v2 schemas from `app.core.schemas`, and
exposes helper lookups for difficulty metadata encoded in case tags.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.schemas import EvalCase, EvalDataset

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
_VALID_DIFFICULTIES = {"easy", "medium", "hard"}


class DatasetNotFoundError(LookupError):
    """Raised when a requested evaluation dataset name cannot be found."""


def load_dataset_from_path(path: Path) -> EvalDataset:
    """Read and validate a single `EvalDataset` JSON file from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)


def list_datasets(datasets_dir: Path | None = None) -> list[EvalDataset]:
    """Load and return all built-in JSON evaluation datasets sorted by name."""
    root = datasets_dir or DATASETS_DIR
    if not root.exists():
        return []
    datasets: list[EvalDataset] = []
    for json_path in sorted(root.glob("*.json")):
        datasets.append(load_dataset_from_path(json_path))
    datasets.sort(key=lambda ds: ds.name)
    return datasets


def list_dataset_names(datasets_dir: Path | None = None) -> list[str]:
    """Return the sorted list of available dataset names."""
    return [ds.name for ds in list_datasets(datasets_dir)]


def get_dataset(name: str, datasets_dir: Path | None = None) -> EvalDataset:
    """Fetch a built-in evaluation dataset by name or raise `DatasetNotFoundError`."""
    normalized = name.strip().lower()
    for dataset in list_datasets(datasets_dir):
        if dataset.name.lower() == normalized:
            return dataset
    available = ", ".join(list_dataset_names(datasets_dir)) or "none"
    raise DatasetNotFoundError(
        f"Evaluation dataset {name!r} not found. Available datasets: {available}."
    )


def resolve_case_difficulty(case: EvalCase) -> str:
    """Extract normalized difficulty (`easy`, `medium`, `hard`) from case tags."""
    for tag in case.tags:
        lower = tag.strip().lower()
        if lower.startswith("difficulty:"):
            level = lower.split(":", 1)[1].strip()
            if level in _VALID_DIFFICULTIES:
                return level
        if lower in _VALID_DIFFICULTIES:
            return lower
    return "medium"
