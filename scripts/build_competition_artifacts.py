#!/usr/bin/env python3
"""Build offline retrieval artifacts for deterministic competition inference."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omnilex.competition.artifacts import ArtifactManifest, write_manifest
from omnilex.competition.contracts import DEFAULT_SUBMISSION_CONTRACT
from omnilex.competition.data import CompetitionData
from omnilex.competition.pipeline import (
    build_candidate_documents,
    build_case_map,
    build_law_maps,
    build_positive_query_map,
    is_case_citation,
    normalize_rows,
    parse_labels,
)
from omnilex.retrieval.bm25_index import BM25Index, save_jsonl_corpus


DEFAULT_DENSE_MODEL = "BAAI/bge-m3"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline competition artifacts.")
    parser.add_argument("--bundle", type=Path, help="Path to the competition zip bundle")
    parser.add_argument("--data-dir", type=Path, help="Directory containing extracted competition CSVs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where bundle artifacts are written")
    parser.add_argument("--artifact-id", default="hybrid-v1")
    parser.add_argument("--corpus-version", default="laws-courts-v1")
    parser.add_argument("--train-data-version", default="train-v1")
    parser.add_argument("--code-version", default=git_code_version())
    parser.add_argument("--dense-model", default=DEFAULT_DENSE_MODEL)
    parser.add_argument("--dense-top-k", type=int, default=160)
    parser.add_argument("--sparse-top-k", type=int, default=160)
    parser.add_argument("--rerank-top-k", type=int, default=64)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--include-reranker", action="store_true")
    parser.add_argument("--positive-query-snippets", type=int, default=3)
    parser.add_argument("--max-law-chars", type=int, default=1400)
    parser.add_argument("--max-court-chars", type=int, default=1200)
    return parser.parse_args(argv)


def git_code_version() -> str:
    """Resolve a short code version without failing when git metadata is unavailable."""
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def encode_candidate_documents(documents: list[str], model_name: str) -> np.ndarray:
    """Embed candidate retrieval documents with a sentence-transformers encoder."""
    if not documents:
        return np.zeros((0, 0), dtype=np.float32)

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(model_name)
    encoded = np.asarray(
        embedder.encode(
            [f"passage: {text}" for text in documents],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )
    return normalize_rows(encoded)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data = CompetitionData(bundle=args.bundle, data_dir=args.data_dir)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = data.load_csv("train.csv")
    laws_df = data.load_csv("laws_de.csv")

    candidate_citations = sorted(
        {
            citation
            for raw in train_df["gold_citations"].fillna("")
            for citation in parse_labels(raw)
        }
    )
    case_citations = {citation for citation in candidate_citations if is_case_citation(citation)}
    law_exact_map, law_base_map = build_law_maps(laws_df, max_chars=args.max_law_chars)
    case_map = build_case_map(data, case_citations=case_citations, max_chars=args.max_court_chars)
    positive_query_map = build_positive_query_map(
        train_df,
        limit_per_citation=args.positive_query_snippets,
    )
    candidate_docs, rerank_docs = build_candidate_documents(
        candidate_citations=candidate_citations,
        law_exact_map=law_exact_map,
        law_base_map=law_base_map,
        case_map=case_map,
        positive_query_map=positive_query_map,
    )
    candidate_dense = encode_candidate_documents(candidate_docs, model_name=args.dense_model)

    save_jsonl_corpus(
        [
            {
                "citation": citation,
                "retrieval_document": doc,
                "rerank_document": rerank_doc,
            }
            for citation, doc, rerank_doc in zip(candidate_citations, candidate_docs, rerank_docs)
        ],
        output_dir / "candidate_docs.jsonl",
    )
    (output_dir / "candidate_citations.json").write_text(
        json.dumps(candidate_citations, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(output_dir / "candidate_dense.npy", candidate_dense)
    BM25Index(
        [{"citation": citation, "text": doc} for citation, doc in zip(candidate_citations, candidate_docs)]
    ).save(output_dir / "bm25.pkl")

    manifest = ArtifactManifest(
        artifact_id=args.artifact_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        corpus_version=args.corpus_version,
        train_data_version=args.train_data_version,
        code_version=args.code_version,
        bundle_format_version=DEFAULT_SUBMISSION_CONTRACT.bundle_format_version,
        retrievers=[
            {"name": "dense", "model_name": args.dense_model, "top_k": args.dense_top_k},
            {"name": "sparse", "model_name": "bm25", "top_k": args.sparse_top_k},
        ],
        reranker={
            "enabled": args.include_reranker,
            "model_name": args.reranker_model,
            "top_k": args.rerank_top_k,
        },
        paths={
            "candidate_citations": Path("candidate_citations.json"),
            "candidate_dense": Path("candidate_dense.npy"),
            "candidate_docs": Path("candidate_docs.jsonl"),
            "bm25_index": Path("bm25.pkl"),
        },
        checks={"python": "3.10", "min_notebook_code_version": args.code_version},
    )
    write_manifest(output_dir, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
