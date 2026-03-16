#!/usr/bin/env python3
"""Append a single experiment record to the shared registry."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omnilex.competition.registry import append_registry_row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append one row to the experiment registry.")
    parser.add_argument("--registry", type=Path, default=PROJECT_ROOT / "experiments" / "registry.csv")
    parser.add_argument("--timestamp", default=datetime.now(timezone.utc).isoformat())
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--parent-id", default="")
    parser.add_argument("--scope", default="")
    parser.add_argument("--status", default="")
    parser.add_argument("--local-metric", default="")
    parser.add_argument("--public-score", default="")
    parser.add_argument("--artifact", default="")
    parser.add_argument("--artifact-id", default="")
    parser.add_argument("--notebook-version", default="")
    parser.add_argument("--runtime-status", default="")
    parser.add_argument("--decision", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--notes", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    append_registry_row(
        args.registry,
        {
            "timestamp": args.timestamp,
            "experiment_id": args.experiment_id,
            "parent_id": args.parent_id,
            "scope": args.scope,
            "status": args.status,
            "local_metric": args.local_metric,
            "public_score": args.public_score,
            "artifact": args.artifact,
            "artifact_id": args.artifact_id,
            "notebook_version": args.notebook_version,
            "runtime_status": args.runtime_status,
            "decision": args.decision,
            "reason": args.reason,
            "notes": args.notes,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
