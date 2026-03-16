"""Tests for competition data loading and validation split helpers."""

from __future__ import annotations

import zipfile

from omnilex.competition.data import (
    CompetitionData,
    find_default_bundle,
    find_default_data_dir,
    resolve_competition_sources,
    resolve_primary_validation_ids,
)


def test_resolve_primary_validation_ids_prefers_existing_val_csv(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,Art. 1 OR\n",
        encoding="utf-8",
    )

    selected = resolve_primary_validation_ids(data_dir=data_dir, split_dir=tmp_path / "splits")

    assert selected == ["q1"]


def test_competition_data_reads_csv_from_zip_bundle(tmp_path):
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("train.csv", "query_id,query,gold_citations\nq1,test,Art. 1 OR\n")

    data = CompetitionData(bundle=bundle, data_dir=None)
    loaded = data.load_csv("train.csv")

    assert loaded["query_id"].tolist() == ["q1"]


def test_competition_data_iter_csv_chunks_reads_chunked_rows(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "court_considerations.csv").write_text(
        "citation,text\nA,alpha\nB,beta\nC,gamma\n",
        encoding="utf-8",
    )

    data = CompetitionData(bundle=None, data_dir=data_dir)
    chunks = list(data.iter_csv_chunks("court_considerations.csv", chunksize=2))

    assert [len(chunk) for chunk in chunks] == [2, 1]


def test_resolve_primary_validation_ids_persists_fallback_split(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_rows = "query_id,query,gold_citations\n" + "\n".join(
        f"q{i},query {i},Art. {i} OR" for i in range(20)
    )
    (data_dir / "train.csv").write_text(train_rows + "\n", encoding="utf-8")

    split_ids = resolve_primary_validation_ids(data_dir=data_dir, split_dir=tmp_path / "splits")

    assert len(split_ids) == 3
    assert (tmp_path / "splits" / "primary_val_query_ids.txt").exists()


def test_resolve_primary_validation_ids_reuses_persisted_split_membership(tmp_path):
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "splits"
    data_dir.mkdir()
    train_rows = "query_id,query,gold_citations\n" + "\n".join(
        f"q{i},query {i},Art. {i} OR" for i in range(20)
    )
    (data_dir / "train.csv").write_text(train_rows + "\n", encoding="utf-8")

    first = resolve_primary_validation_ids(data_dir=data_dir, split_dir=split_dir)
    persisted = (split_dir / "primary_val_query_ids.txt").read_text(encoding="utf-8").splitlines()
    second = resolve_primary_validation_ids(data_dir=data_dir, split_dir=split_dir)

    assert first == persisted
    assert second == persisted


def test_find_default_data_dir_prefers_local_project_data(tmp_path):
    project_root = tmp_path / "project"
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True)

    assert find_default_data_dir(project_root) == data_dir


def test_find_default_bundle_prefers_project_zip(tmp_path):
    project_root = tmp_path / "project"
    bundle = project_root / "llm-agentic-legal-information-retrieval.zip"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"zip")

    assert find_default_bundle(project_root) == bundle


def test_resolve_competition_sources_prefers_explicit_data_dir_over_discovered_bundle(tmp_path):
    project_root = tmp_path / "project"
    data_dir = tmp_path / "explicit-data"
    bundle = project_root / "llm-agentic-legal-information-retrieval.zip"
    data_dir.mkdir()
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"zip")

    resolved_bundle, resolved_data_dir = resolve_competition_sources(
        project_root=project_root,
        bundle=None,
        data_dir=data_dir,
    )

    assert resolved_bundle is None
    assert resolved_data_dir == data_dir
