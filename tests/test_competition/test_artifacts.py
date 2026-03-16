"""Tests for competition artifact manifest validation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from omnilex.competition.artifacts import ArtifactManifest, load_bundle_arrays, load_manifest
from scripts.build_competition_artifacts import main
from omnilex.retrieval.bm25_index import BM25Index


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


def test_build_artifacts_writes_manifest_and_dense_matrix(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.csv").write_text(
        "query_id,query,gold_citations\nq1,test,Art. 1 OR\n",
        encoding="utf-8",
    )
    (data_dir / "laws_de.csv").write_text(
        "citation,text,title\nArt. 1 OR,Contract text,OR\n",
        encoding="utf-8",
    )
    (data_dir / "court_considerations.csv").write_text(
        "citation,text\nBGE 1,test court text\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "scripts.build_competition_artifacts.encode_candidate_documents",
        lambda docs, model_name: np.zeros((len(docs), 4), dtype=np.float32),
    )

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(tmp_path / "bundle"),
            "--dense-model",
            "dummy-model",
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "bundle" / "manifest.json").exists()
    assert (tmp_path / "bundle" / "candidate_citations.json").exists()
    assert (tmp_path / "bundle" / "candidate_dense.npy").exists()
    assert (tmp_path / "bundle" / "candidate_docs.jsonl").exists()
    assert (tmp_path / "bundle" / "bm25.pkl").exists()

    manifest = load_manifest(tmp_path / "bundle" / "manifest.json")
    assert manifest.paths["bm25_index"].name == "bm25.pkl"
    assert manifest.paths["candidate_docs"].name == "candidate_docs.jsonl"


def test_load_bundle_arrays_rejects_misaligned_dense_matrix(tmp_path):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "candidate_citations.json").write_text('["Art. 1 OR"]', encoding="utf-8")
    np.save(bundle_dir / "candidate_dense.npy", np.ones((2, 4), dtype=np.float32))
    (bundle_dir / "candidate_docs.jsonl").write_text(
        '{"citation":"Art. 1 OR","retrieval_document":"doc","rerank_document":"doc"}\n',
        encoding="utf-8",
    )
    BM25Index([{"citation": "Art. 1 OR", "text": "doc"}]).save(bundle_dir / "bm25.pkl")
    write_manifest_payload = {
        "artifact_id": "demo",
        "created_at": "2026-03-16T00:00:00Z",
        "corpus_version": "laws-courts-v1",
        "train_data_version": "train-v1",
        "code_version": "abc1234",
        "bundle_format_version": "1",
        "retrievers": [{"name": "dense", "model_name": "dummy-model", "top_k": 160}],
        "reranker": {"enabled": False, "model_name": "", "top_k": 64},
        "paths": {
            "candidate_citations": "candidate_citations.json",
            "candidate_dense": "candidate_dense.npy",
            "candidate_docs": "candidate_docs.jsonl",
            "bm25_index": "bm25.pkl",
        },
        "checks": {"python": "3.10", "min_notebook_code_version": "abc1234"},
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(write_manifest_payload), encoding="utf-8")

    manifest = load_manifest(bundle_dir / "manifest.json")
    with pytest.raises(ValueError):
        load_bundle_arrays(bundle_dir, manifest)
