"""Tests for competition artifact manifest validation."""

from __future__ import annotations

import json

import pytest

from omnilex.competition.artifacts import ArtifactManifest, load_manifest


def test_load_manifest_requires_all_declared_paths(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "manifest.json").write_text(
        '{"artifact_id":"demo","bundle_format_version":"1","paths":{"candidate_dense":"candidate_dense.npy"}}',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        load_manifest(bundle_dir / "manifest.json")


def test_artifact_manifest_rejects_missing_retriever_metadata(tmp_path):
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text('{"artifact_id":"demo"}', encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(bad_manifest)


def test_load_manifest_rejects_missing_required_top_level_fields(tmp_path):
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text(
        '{"artifact_id":"demo","created_at":"2026-03-16T00:00:00Z","paths":{},"retrievers":[],"reranker":{},"checks":{}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(bad_manifest)


def test_load_manifest_accepts_valid_bundle_and_resolves_paths(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "candidate_dense.npy").write_bytes(b"123")
    (bundle_dir / "candidate_docs.jsonl").write_text("", encoding="utf-8")
    (bundle_dir / "candidate_citations.json").write_text("[]", encoding="utf-8")
    (bundle_dir / "bm25.pkl").write_bytes(b"123")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_id": "demo",
                "created_at": "2026-03-16T00:00:00Z",
                "corpus_version": "laws-courts-v1",
                "train_data_version": "train-val-v1",
                "code_version": "abc1234",
                "bundle_format_version": "1",
                "retrievers": [{"name": "dense", "model_name": "BAAI/bge-m3", "top_k": 160}],
                "reranker": {"enabled": False, "model_name": "", "top_k": 64},
                "paths": {
                    "candidate_citations": "candidate_citations.json",
                    "candidate_dense": "candidate_dense.npy",
                    "candidate_docs": "candidate_docs.jsonl",
                    "bm25_index": "bm25.pkl",
                },
                "checks": {"python": "3.10", "min_notebook_code_version": "abc1234"},
            }
        ),
        encoding="utf-8",
    )

    manifest = load_manifest(bundle_dir / "manifest.json")

    assert isinstance(manifest, ArtifactManifest)
    assert manifest.artifact_id == "demo"
    assert manifest.paths["candidate_dense"].name == "candidate_dense.npy"


def test_load_manifest_rejects_bundle_version_mismatch(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "candidate_dense.npy").write_bytes(b"123")
    (bundle_dir / "candidate_docs.jsonl").write_text("", encoding="utf-8")
    (bundle_dir / "candidate_citations.json").write_text("[]", encoding="utf-8")
    (bundle_dir / "bm25.pkl").write_bytes(b"123")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_id": "demo",
                "created_at": "2026-03-16T00:00:00Z",
                "corpus_version": "laws-courts-v1",
                "train_data_version": "train-val-v1",
                "code_version": "abc1234",
                "bundle_format_version": "999",
                "retrievers": [{"name": "dense", "model_name": "BAAI/bge-m3", "top_k": 160}],
                "reranker": {"enabled": False, "model_name": "", "top_k": 64},
                "paths": {
                    "candidate_citations": "candidate_citations.json",
                    "candidate_dense": "candidate_dense.npy",
                    "candidate_docs": "candidate_docs.jsonl",
                    "bm25_index": "bm25.pkl",
                },
                "checks": {"python": "3.10", "min_notebook_code_version": "abc1234"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(bundle_dir / "manifest.json")


def test_load_manifest_rejects_missing_required_check_keys(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "candidate_dense.npy").write_bytes(b"123")
    (bundle_dir / "candidate_docs.jsonl").write_text("", encoding="utf-8")
    (bundle_dir / "candidate_citations.json").write_text("[]", encoding="utf-8")
    (bundle_dir / "bm25.pkl").write_bytes(b"123")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_id": "demo",
                "created_at": "2026-03-16T00:00:00Z",
                "corpus_version": "laws-courts-v1",
                "train_data_version": "train-val-v1",
                "code_version": "abc1234",
                "bundle_format_version": "1",
                "retrievers": [{"name": "dense", "model_name": "BAAI/bge-m3", "top_k": 160}],
                "reranker": {"enabled": False, "model_name": "", "top_k": 64},
                "paths": {
                    "candidate_citations": "candidate_citations.json",
                    "candidate_dense": "candidate_dense.npy",
                    "candidate_docs": "candidate_docs.jsonl",
                    "bm25_index": "bm25.pkl",
                },
                "checks": {"python": "3.10"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(bundle_dir / "manifest.json")


def test_load_manifest_rejects_missing_required_artifact_path_keys(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "candidate_dense.npy").write_bytes(b"123")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_id": "demo",
                "created_at": "2026-03-16T00:00:00Z",
                "corpus_version": "laws-courts-v1",
                "train_data_version": "train-val-v1",
                "code_version": "abc1234",
                "bundle_format_version": "1",
                "retrievers": [{"name": "dense", "model_name": "BAAI/bge-m3", "top_k": 160}],
                "reranker": {"enabled": False, "model_name": "", "top_k": 64},
                "paths": {"candidate_dense": "candidate_dense.npy"},
                "checks": {"python": "3.10", "min_notebook_code_version": "abc1234"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(bundle_dir / "manifest.json")
