"""Tests for experiment registry helpers and submission-gating logic."""

from __future__ import annotations

import csv

from omnilex.competition.registry import SubmissionDecision, append_registry_row, should_submit
from scripts.record_experiment import main


def test_should_submit_accepts_clear_metric_gain():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.077,
        current_gold_top20=0.42,
        candidate_gold_top20=0.42,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.0,
        wins_minus_losses_ratio=0.0,
        runtime_status="ok",
        format_status="ok",
        dry_run_passed=True,
    )
    assert isinstance(decision, SubmissionDecision)
    assert decision.decision == "submit"


def test_should_submit_rejects_major_regression():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.068,
        current_gold_top20=0.42,
        candidate_gold_top20=0.45,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.0,
        wins_minus_losses_ratio=0.0,
        runtime_status="ok",
        format_status="ok",
        dry_run_passed=True,
    )
    assert decision.decision == "hold"


def test_should_submit_rejects_failed_runtime_or_dry_run():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.080,
        current_gold_top20=0.42,
        candidate_gold_top20=0.43,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.0,
        wins_minus_losses_ratio=0.0,
        runtime_status="timeout",
        format_status="ok",
        dry_run_passed=False,
    )
    assert decision.decision == "hold"


def test_should_submit_accepts_coverage_gain_without_macro_gain():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.073,
        current_gold_top20=0.42,
        candidate_gold_top20=0.435,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.0,
        wins_minus_losses_ratio=0.0,
        runtime_status="ok",
        format_status="ok",
        dry_run_passed=True,
    )
    assert decision.decision == "submit"


def test_should_submit_rejects_bucket_regression():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.076,
        current_gold_top20=0.42,
        candidate_gold_top20=0.43,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.02,
        wins_minus_losses_ratio=0.0,
        runtime_status="ok",
        format_status="ok",
        dry_run_passed=True,
    )
    assert decision.decision == "hold"


def test_should_submit_rejects_wins_minus_losses_drop():
    decision = should_submit(
        current_best_macro_f1=0.071,
        candidate_macro_f1=0.076,
        current_gold_top20=0.42,
        candidate_gold_top20=0.43,
        current_gold_top50=0.58,
        candidate_gold_top50=0.58,
        bucket_drop=0.0,
        wins_minus_losses_ratio=-0.06,
        runtime_status="ok",
        format_status="ok",
        dry_run_passed=True,
    )
    assert decision.decision == "hold"


def test_append_registry_row_backfills_new_columns(tmp_path):
    registry = tmp_path / "registry.csv"
    registry.write_text(
        "timestamp,experiment_id,parent_id,scope,status,local_metric,public_score,artifact,notes\n",
        encoding="utf-8",
    )
    row = {
        "timestamp": "2026-03-16T12:00:00Z",
        "experiment_id": "hybrid_v1",
        "parent_id": "rules_v1",
        "scope": "local",
        "status": "complete",
        "local_metric": "0.0812",
        "public_score": "",
        "artifact": "artifacts/hybrid_v1",
        "artifact_id": "hybrid_v1_bundle",
        "notebook_version": "",
        "runtime_status": "ok",
        "decision": "submit",
        "reason": "macro gain >= 0.005",
        "notes": "stable local gain",
    }
    append_registry_row(registry, row)
    header = registry.read_text(encoding="utf-8").splitlines()[0]
    assert "artifact_id" in header
    assert "decision" in header


def test_append_registry_row_preserves_quoted_notes_with_commas(tmp_path):
    registry = tmp_path / "registry.csv"
    registry.write_text(
        'timestamp,experiment_id,parent_id,scope,status,local_metric,public_score,artifact,notes\n'
        '2026-03-15T12:00:00Z,rules_v1,,local,complete,0.5396,,scripts/run_kaggle_rules_submission.py,"note, with comma"\n',
        encoding="utf-8",
    )
    append_registry_row(registry, {"timestamp": "2026-03-16T12:00:00Z", "experiment_id": "hybrid_v1"})
    rows = list(csv.DictReader(registry.open(encoding="utf-8")))
    assert rows[0]["notes"] == "note, with comma"


def test_append_registry_row_uses_documented_header_order(tmp_path):
    registry = tmp_path / "registry.csv"
    append_registry_row(registry, {"timestamp": "2026-03-16T12:00:00Z", "experiment_id": "hybrid_v1"})
    header = registry.read_text(encoding="utf-8").splitlines()[0]
    assert header == "timestamp,experiment_id,parent_id,scope,status,local_metric,public_score,artifact,artifact_id,notebook_version,runtime_status,decision,reason,notes"


def test_record_experiment_cli_appends_one_row(tmp_path):
    registry = tmp_path / "registry.csv"
    registry.write_text(
        'timestamp,experiment_id,parent_id,scope,status,local_metric,public_score,artifact,notes\n'
        '2026-03-15T12:00:00Z,rules_v1,,local,complete,0.5396,,scripts/run_kaggle_rules_submission.py,"note, with comma"\n',
        encoding="utf-8",
    )
    exit_code = main(
        [
            "--registry",
            str(registry),
            "--experiment-id",
            "hybrid_v1",
            "--scope",
            "local",
            "--status",
            "complete",
            "--local-metric",
            "0.0812",
            "--artifact",
            "artifacts/hybrid_v1",
            "--artifact-id",
            "hybrid_v1_bundle",
        ]
    )
    rows = list(csv.DictReader(registry.open(encoding="utf-8")))
    assert exit_code == 0
    assert len(rows) == 2
    assert rows[0]["notes"] == "note, with comma"
    assert rows[1]["experiment_id"] == "hybrid_v1"
