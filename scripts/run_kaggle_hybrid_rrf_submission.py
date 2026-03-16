#!/usr/bin/env python3
"""Compatibility wrapper for the shared Kaggle submission entrypoint."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_competition_artifacts import main as build_artifacts_main
from scripts.run_kaggle_competition_submission import main as submission_main


DEFAULT_OUTPUT = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else PROJECT_ROOT / "submission_hybrid_rrf_v6.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a hybrid sparse+dense+rereank submission.")
    parser.add_argument("--artifact-dir", type=Path, help="Prepared artifact directory. If omitted, build one on the fly.")
    parser.add_argument("--bundle", type=Path, help="Path to the competition zip bundle")
    parser.add_argument("--data-dir", type=Path, help="Directory containing extracted CSV files")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dense-model")
    parser.add_argument("--dense-top-k", type=int, default=160)
    parser.add_argument("--sparse-top-k", type=int, default=160)
    parser.add_argument("--rerank-top-k", type=int, default=64)
    parser.add_argument("--positive-query-snippets", type=int, default=3)
    parser.add_argument("--max-law-chars", type=int, default=1400)
    parser.add_argument("--max-court-chars", type=int, default=1200)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--disable-reranker", action="store_true")
    return parser.parse_args(argv)


def _build_legacy_artifacts(args: argparse.Namespace, output_dir: Path) -> int:
    build_argv = ["--output-dir", str(output_dir)]
    if args.dense_model is not None:
        build_argv.extend(["--dense-model", args.dense_model])
    if not args.disable_reranker:
        build_argv.append("--include-reranker")
    if args.bundle is not None:
        build_argv.extend(["--bundle", str(args.bundle)])
    if args.data_dir is not None:
        build_argv.extend(["--data-dir", str(args.data_dir)])
    build_argv.extend(
        [
            "--dense-top-k",
            str(args.dense_top_k),
            "--sparse-top-k",
            str(args.sparse_top_k),
            "--rerank-top-k",
            str(args.rerank_top_k),
            "--positive-query-snippets",
            str(args.positive_query_snippets),
            "--max-law-chars",
            str(args.max_law_chars),
            "--max-court-chars",
            str(args.max_court_chars),
        ]
    )
    return int(build_artifacts_main(build_argv) or 0)


def _forward_submission(args: argparse.Namespace, artifact_dir: Path) -> int:
    submit_argv = [
        "--artifact-dir",
        str(artifact_dir),
        "--split",
        args.split,
        "--output",
        str(args.output),
        "--dense-top-k",
        str(args.dense_top_k),
        "--sparse-top-k",
        str(args.sparse_top_k),
        "--rerank-top-k",
        str(args.rerank_top_k),
        "--rrf-k",
        str(args.rrf_k),
    ]
    if args.dense_model is not None:
        submit_argv.extend(["--dense-model", args.dense_model])
    if args.bundle is not None:
        submit_argv.extend(["--bundle", str(args.bundle)])
    if args.data_dir is not None:
        submit_argv.extend(["--data-dir", str(args.data_dir)])
    if args.disable_reranker:
        submit_argv.append("--disable-reranker")
    return int(submission_main(submit_argv) or 0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.artifact_dir is not None:
        return _forward_submission(args, args.artifact_dir)

    with tempfile.TemporaryDirectory(prefix="omnilex-hybrid-") as temp_dir:
        artifact_dir = Path(temp_dir)
        build_exit = _build_legacy_artifacts(args, artifact_dir)
        if build_exit != 0:
            return build_exit
        return _forward_submission(args, artifact_dir)


if __name__ == "__main__":
    raise SystemExit(main())
