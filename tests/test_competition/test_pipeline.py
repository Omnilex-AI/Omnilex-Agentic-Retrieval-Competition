"""Tests for extracted competition retrieval pipeline helpers."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from omnilex.competition.artifacts import ArtifactManifest, write_manifest
from omnilex.competition.contracts import DEFAULT_SUBMISSION_CONTRACT
from omnilex.competition.pipeline import CandidateScore, finalize_predictions, rrf_fuse
from omnilex.retrieval.bm25_index import BM25Index, save_jsonl_corpus
from scripts.run_kaggle_hybrid_rrf_submission import main as hybrid_main
from scripts.run_kaggle_competition_submission import main
from scripts.run_kaggle_rules_submission import main as rules_main


def test_finalize_predictions_uses_contract_fallback():
    assert finalize_predictions(
        candidate_scores=[],
        max_predictions=18,
        fallback_citation="Art. 100 Abs. 1 BGG",
    ) == ["Art. 100 Abs. 1 BGG"]


def test_rrf_fuse_rewards_items_seen_by_multiple_retrievers():
    fused = rrf_fuse([[3, 1, 2], [1, 3]], rrf_k=60)

    assert fused[3] > fused[2]


def test_finalize_predictions_prefers_source_count_then_explicit_flag_then_citation():
    ranked = finalize_predictions(
        candidate_scores=[
            CandidateScore("Art. 2 OR", fused_score=5.0, rerank_score=1.0, source_count=1, explicit_match=False),
            CandidateScore("Art. 1 OR", fused_score=5.0, rerank_score=1.0, source_count=2, explicit_match=False),
            CandidateScore("Art. 3 OR", fused_score=5.0, rerank_score=1.0, source_count=2, explicit_match=True),
        ],
        max_predictions=3,
        fallback_citation="Art. 100 Abs. 1 BGG",
    )

    assert ranked == ["Art. 3 OR", "Art. 1 OR", "Art. 2 OR"]


def test_finalize_predictions_injects_explicit_citation_when_reranker_misses_it():
    ranked = finalize_predictions(
        candidate_scores=[CandidateScore("Art. 2 OR", 4.0, 2.0, 2, False)],
        explicit_citations=["Art. 1 OR"],
        max_predictions=2,
        fallback_citation="Art. 100 Abs. 1 BGG",
    )

    assert ranked[0] == "Art. 1 OR"


def test_finalize_predictions_deduplicates_repeated_citations():
    ranked = finalize_predictions(
        candidate_scores=[
            CandidateScore("Art. 1 OR", 5.0, 2.0, 2, False),
            CandidateScore("Art. 1 OR", 4.0, 1.0, 1, False),
        ],
        max_predictions=3,
        fallback_citation="Art. 100 Abs. 1 BGG",
    )

    assert ranked == ["Art. 1 OR"]


def write_fake_bundle(bundle_dir):
    candidate_citations = ["Art. 1 OR"]
    (bundle_dir / "candidate_citations.json").write_text(json.dumps(candidate_citations), encoding="utf-8")
    np.save(bundle_dir / "candidate_dense.npy", np.ones((1, 4), dtype=np.float32))
    save_jsonl_corpus(
        [
            {
                "citation": "Art. 1 OR",
                "retrieval_document": "citation: Art. 1 OR law: Contract text",
                "rerank_document": "citation: Art. 1 OR law: Contract text",
            }
        ],
        bundle_dir / "candidate_docs.jsonl",
    )
    BM25Index([{"citation": "Art. 1 OR", "text": "citation: Art. 1 OR law: Contract text"}]).save(
        bundle_dir / "bm25.pkl"
    )
    write_manifest(
        bundle_dir,
        ArtifactManifest(
            artifact_id="demo",
            created_at="2026-03-16T00:00:00Z",
            corpus_version="laws-courts-v1",
            train_data_version="train-v1",
            code_version="abc1234",
            bundle_format_version=DEFAULT_SUBMISSION_CONTRACT.bundle_format_version,
            retrievers=[
                {"name": "dense", "model_name": "dummy-model", "top_k": 160},
                {"name": "sparse", "model_name": "bm25", "top_k": 160},
            ],
            reranker={"enabled": False, "model_name": "", "top_k": 64},
            paths={
                "candidate_citations": bundle_dir / "candidate_citations.json",
                "candidate_dense": bundle_dir / "candidate_dense.npy",
                "candidate_docs": bundle_dir / "candidate_docs.jsonl",
                "bm25_index": bundle_dir / "bm25.pkl",
            },
            checks={"python": "3.10", "min_notebook_code_version": "abc1234"},
        ),
    )


def test_submission_entrypoint_writes_contract_compliant_csv(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,Art. 1 OR\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)

    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.encode_queries",
        lambda queries, model_name: np.ones((len(queries), 4), dtype=np.float32),
    )
    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_optional_reranker",
        lambda *args, **kwargs: (None, None, "cpu"),
    )

    output_path = tmp_path / "submission.csv"
    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(bundle_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
            "--disable-reranker",
        ]
    )

    assert exit_code == 0
    df = pd.read_csv(output_path)
    assert list(df.columns) == ["query_id", "predicted_citations"]
    assert df.loc[0, "predicted_citations"]


def test_submission_entrypoint_uses_manifest_dense_model_by_default(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,Art. 1 OR\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)
    output_path = tmp_path / "submission.csv"
    captured = {}

    def fake_encode(queries, model_name):
        captured["model_name"] = model_name
        return np.ones((len(queries), 4), dtype=np.float32)

    monkeypatch.setattr("scripts.run_kaggle_competition_submission.encode_queries", fake_encode)
    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_optional_reranker",
        lambda *args, **kwargs: (None, None, "cpu"),
    )

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
                str(bundle_dir),
                "--split",
                "val",
                "--output",
                str(output_path),
                "--disable-reranker",
            ]
        )

    assert exit_code == 0
    assert captured["model_name"] == "dummy-model"


def test_submission_entrypoint_falls_back_when_dense_or_reranker_loading_fails(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)
    output_path = tmp_path / "submission.csv"

    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_bundle_arrays",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("missing dense bundle")),
    )
    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_optional_reranker",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("reranker unavailable")),
    )

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(bundle_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert "Art. 100 Abs. 1 BGG" in pd.read_csv(output_path).loc[0, "predicted_citations"]


def test_submission_entrypoint_falls_back_on_embedding_dimension_mismatch(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)
    output_path = tmp_path / "submission.csv"

    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.encode_queries",
        lambda queries, model_name: np.ones((len(queries), 3), dtype=np.float32),
    )
    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_optional_reranker",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("reranker unavailable")),
    )

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(bundle_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert "Art. 100 Abs. 1 BGG" in pd.read_csv(output_path).loc[0, "predicted_citations"]


def test_submission_entrypoint_falls_back_when_dense_encoder_initialization_fails(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "val.csv").write_text(
        "query_id,query,gold_citations\nq1,test,\n",
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)
    output_path = tmp_path / "submission.csv"

    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.encode_queries",
        lambda queries, model_name: (_ for _ in ()).throw(RuntimeError("encoder unavailable")),
    )
    monkeypatch.setattr(
        "scripts.run_kaggle_competition_submission.load_optional_reranker",
        lambda *args, **kwargs: (None, None, "cpu"),
    )

    exit_code = main(
        [
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(bundle_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert "Art. 100 Abs. 1 BGG" in pd.read_csv(output_path).loc[0, "predicted_citations"]


def test_hybrid_wrapper_builds_artifacts_when_artifact_dir_missing(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_path = tmp_path / "submission_hybrid_rrf_v6.csv"
    captured = {"build_argv": None, "submit_argv": None}

    def fake_build(argv):
        captured["build_argv"] = argv
        artifact_dir = Path(argv[argv.index("--output-dir") + 1])
        artifact_dir.mkdir(exist_ok=True)
        write_fake_bundle(artifact_dir)
        return 0

    def fake_submission(argv):
        captured["submit_argv"] = argv
        return 0

    monkeypatch.setattr("scripts.run_kaggle_hybrid_rrf_submission.build_artifacts_main", fake_build)
    monkeypatch.setattr("scripts.run_kaggle_hybrid_rrf_submission.submission_main", fake_submission)

    exit_code = hybrid_main(
        [
            "--data-dir",
            str(data_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert "--output-dir" in captured["build_argv"]
    assert "--include-reranker" in captured["build_argv"]
    built_artifact_dir = captured["build_argv"][captured["build_argv"].index("--output-dir") + 1]
    assert "--artifact-dir" in captured["submit_argv"]
    assert built_artifact_dir in captured["submit_argv"]
    assert "--output" in captured["submit_argv"]
    assert str(output_path) in captured["submit_argv"]


def test_hybrid_wrapper_uses_manifest_dense_model_for_prebuilt_artifacts(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    write_fake_bundle(bundle_dir)
    output_path = tmp_path / "submission_hybrid_rrf_v6.csv"
    captured = {"submit_argv": None}

    monkeypatch.setattr(
        "scripts.run_kaggle_hybrid_rrf_submission.submission_main",
        lambda argv: captured.__setitem__("submit_argv", argv) or 0,
    )

    exit_code = hybrid_main(
        [
            "--artifact-dir",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--split",
            "val",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert "--artifact-dir" in captured["submit_argv"]
    assert "--dense-model" not in captured["submit_argv"]


def test_rules_submission_validation_score_matches_written_predictions(tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    citations = [f"Art. {index} OR" for index in range(1, 36)]
    (data_dir / "val.csv").write_text(
        f"query_id,query,gold_citations\nq1,test,{citations[24]}\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "submission.csv"

    monkeypatch.setattr(
        "scripts.run_kaggle_rules_submission.RuleBasedRetriever.predict",
        lambda self, query, max_predictions: citations[:max_predictions],
    )

    previous_argv = list(sys.argv)
    sys.argv = [
        "run_kaggle_rules_submission.py",
        "--data-dir",
        str(data_dir),
        "--split",
        "val",
        "--output",
        str(output_path),
        "--max-predictions",
        "35",
    ]
    try:
        rules_main()
    finally:
        sys.argv = previous_argv

    captured = capsys.readouterr()
    assert "Validation macro_f1: 0.0000" in captured.out
    written = pd.read_csv(output_path).loc[0, "predicted_citations"].split(";")
    assert len(written) == DEFAULT_SUBMISSION_CONTRACT.max_predictions
    assert citations[24] not in written
