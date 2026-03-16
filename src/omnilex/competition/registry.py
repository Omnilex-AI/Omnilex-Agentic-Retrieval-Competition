"""Experiment registry helpers and submission-gating logic."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


EXPECTED_REGISTRY_HEADER = [
    "timestamp",
    "experiment_id",
    "parent_id",
    "scope",
    "status",
    "local_metric",
    "public_score",
    "artifact",
    "artifact_id",
    "notebook_version",
    "runtime_status",
    "decision",
    "reason",
    "notes",
]


@dataclass(frozen=True)
class SubmissionDecision:
    decision: str
    reason: str
    local_metric: float
    runtime_status: str


def should_submit(
    current_best_macro_f1: float,
    candidate_macro_f1: float,
    current_gold_top20: float,
    candidate_gold_top20: float,
    current_gold_top50: float,
    candidate_gold_top50: float,
    bucket_drop: float,
    wins_minus_losses_ratio: float,
    runtime_status: str,
    format_status: str,
    dry_run_passed: bool,
) -> SubmissionDecision:
    if runtime_status != "ok" or format_status != "ok" or not dry_run_passed:
        return SubmissionDecision("hold", "runtime/format/dry-run gate failed", candidate_macro_f1, runtime_status)
    if bucket_drop > 0.01 or wins_minus_losses_ratio <= -0.05:
        return SubmissionDecision("hold", "bucket regression", candidate_macro_f1, runtime_status)
    if candidate_macro_f1 - current_best_macro_f1 >= 0.005:
        return SubmissionDecision("submit", "macro gain >= 0.005", candidate_macro_f1, runtime_status)
    if candidate_macro_f1 - current_best_macro_f1 < -0.002:
        return SubmissionDecision("hold", "macro regression > 0.002", candidate_macro_f1, runtime_status)
    if candidate_gold_top20 - current_gold_top20 >= 0.01 and candidate_gold_top50 >= current_gold_top50:
        return SubmissionDecision("submit", "coverage gain without top50 regression", candidate_macro_f1, runtime_status)
    return SubmissionDecision("hold", "insufficient evidence", candidate_macro_f1, runtime_status)


def append_registry_row(path: Path, row: dict[str, str]) -> None:
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPECTED_REGISTRY_HEADER)
        writer.writeheader()
        for existing in existing_rows:
            writer.writerow({column: existing.get(column, "") for column in EXPECTED_REGISTRY_HEADER})
        writer.writerow({column: row.get(column, "") for column in EXPECTED_REGISTRY_HEADER})
