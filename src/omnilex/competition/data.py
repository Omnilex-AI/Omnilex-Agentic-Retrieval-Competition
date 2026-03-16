"""Shared data access helpers for local and Kaggle competition flows."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd


class CompetitionData:
    """Read competition CSV inputs from either an extracted directory or a zip bundle."""

    def __init__(self, bundle: Path | None, data_dir: Path | None) -> None:
        if bundle is None and data_dir is None:
            raise ValueError("Provide --bundle or --data-dir.")
        self.bundle = bundle
        self.data_dir = data_dir

    def open_csv(self, name: str):
        if self.bundle is not None:
            archive = zipfile.ZipFile(self.bundle)
            return archive, archive.open(name)
        assert self.data_dir is not None
        return None, open(self.data_dir / name, "rb")

    def load_csv(self, name: str, **kwargs) -> pd.DataFrame:
        archive, handle = self.open_csv(name)
        try:
            return pd.read_csv(handle, **kwargs)
        finally:
            handle.close()
            if archive is not None:
                archive.close()

    def iter_csv_chunks(self, name: str, chunksize: int) -> Iterator[pd.DataFrame]:
        archive, handle = self.open_csv(name)
        try:
            yield from pd.read_csv(handle, chunksize=chunksize)
        finally:
            handle.close()
            if archive is not None:
                archive.close()


def find_default_bundle(project_root: Path) -> Path | None:
    """Locate the default competition zip bundle in local or Kaggle layouts."""
    candidates = [
        project_root.parent / "llm-agentic-legal-information-retrieval.zip",
        project_root / "llm-agentic-legal-information-retrieval.zip",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        matches = sorted(kaggle_root.rglob("llm-agentic-legal-information-retrieval.zip"))
        if matches:
            return matches[0]
    return None


def find_default_data_dir(project_root: Path) -> Path | None:
    """Locate extracted competition CSVs in local or Kaggle layouts."""
    candidates = [
        project_root / "data",
        Path("/kaggle/input/llm-agentic-legal-information-retrieval"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        for candidate in sorted(kaggle_root.rglob("test.csv")):
            data_dir = candidate.parent
            if data_dir.joinpath("train.csv").exists():
                return data_dir
    return None


def resolve_competition_sources(
    project_root: Path,
    bundle: Path | None,
    data_dir: Path | None,
) -> tuple[Path | None, Path | None]:
    """Resolve bundle/data-dir inputs while letting explicit extracted data win."""
    if data_dir is not None:
        return None, data_dir
    return bundle or find_default_bundle(project_root), find_default_data_dir(project_root)


def resolve_primary_validation_ids(data_dir: Path, split_dir: Path, seed: int = 42) -> list[str]:
    """Resolve the stable primary validation split, persisting fallback membership."""
    val_path = data_dir / "val.csv"
    if val_path.exists():
        return pd.read_csv(val_path)["query_id"].astype(str).tolist()

    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / "primary_val_query_ids.txt"
    if split_path.exists():
        return split_path.read_text(encoding="utf-8").splitlines()

    train_df = pd.read_csv(data_dir / "train.csv")
    validation = train_df.sample(frac=0.15, random_state=seed)["query_id"].astype(str).tolist()
    split_path.write_text("\n".join(validation) + "\n", encoding="utf-8")
    return validation
