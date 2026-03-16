#!/usr/bin/env python3
"""Deterministic Kaggle submission entrypoint backed by prepared artifacts."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omnilex.competition.artifacts import load_bundle_arrays, load_manifest
from omnilex.competition.contracts import DEFAULT_SUBMISSION_CONTRACT
from omnilex.competition.data import CompetitionData, resolve_competition_sources
from omnilex.competition.pipeline import build_predictions, fallback_lexical_plus_rules_inputs


DEFAULT_OUTPUT = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else PROJECT_ROOT / "submission.csv"
BOOK_ALIASES = {
    "ATSG": "ATSG",
    "BGG": "BGG",
    "BV": "BV",
    "CC": "ZGB",
    "CO": "OR",
    "CP": "StGB",
    "CPC": "ZPO",
    "CPP": "StPO",
    "IPRG": "IPRG",
    "IVG": "IVG",
    "JStPO": "JStPO",
    "LAI": "IVG",
    "LCR": "SVG",
    "LDIP": "IPRG",
    "LTF": "BGG",
    "LP": "SchKG",
    "LPGA": "ATSG",
    "LugÜ": "LugÜ",
    "OR": "OR",
    "PrHG": "PrHG",
    "SchKG": "SchKG",
    "StBOG": "StBOG",
    "StGB": "StGB",
    "StPO": "StPO",
    "SVG": "SVG",
    "UVG": "UVG",
    "ZGB": "ZGB",
    "ZPO": "ZPO",
}


class ExplicitCitationExtractor:
    def __init__(self) -> None:
        allowed_books = sorted(BOOK_ALIASES, key=len, reverse=True)
        allowed_book_pattern = "|".join(re.escape(token) for token in allowed_books)
        self.article_pattern = re.compile(
            rf"Art\.?\s*(\d+[a-z]?)\s*(?:Abs\.?\s*(\d+[a-z]?))?(?:\s*lit\.?\s*[a-z])?\s+({allowed_book_pattern})\b"
        )
        self.bge_pattern = re.compile(
            r"\b(BGE\s+\d{1,3}\s+[IVX]+[a-zA-Z]?\s+\d+(?:\s+E\.\s*[\w./-]+)?)\b"
        )
        self.docket_pattern = re.compile(r"\b(\d+[A-Z]_[0-9]+/[0-9]{4}(?:\s+E\.\s*[\w./-]+)?)\b")

    def canonical_book(self, book: str) -> str:
        return BOOK_ALIASES.get(book.rstrip(".,;:)"), book.rstrip(".,;:)"))

    def extract(self, query: str) -> list[str]:
        results: list[str] = []
        seen: set[str] = set()

        for article, paragraph, raw_book in self.article_pattern.findall(query):
            book = self.canonical_book(raw_book)
            candidates = [f"Art. {article} {book}"]
            if paragraph:
                candidates.insert(0, f"Art. {article} Abs. {paragraph} {book}")
            for candidate in candidates:
                if candidate not in seen:
                    seen.add(candidate)
                    results.append(candidate)

        for pattern in (self.bge_pattern, self.docket_pattern):
            for match in pattern.findall(query):
                citation = match.strip().rstrip(".,;:)")
                if citation not in seen:
                    seen.add(citation)
                    results.append(citation)
        return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Kaggle submission from a prepared competition bundle.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Directory containing manifest and prepared artifacts")
    parser.add_argument("--bundle", type=Path, help="Path to the competition zip bundle")
    parser.add_argument("--data-dir", type=Path, help="Directory containing extracted competition CSV files")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dense-model", default=None)
    parser.add_argument("--dense-top-k", type=int, default=160)
    parser.add_argument("--sparse-top-k", type=int, default=160)
    parser.add_argument("--rerank-top-k", type=int, default=64)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--disable-reranker", action="store_true")
    return parser.parse_args(argv)


def encode_queries(queries: list[str], model_name: str) -> np.ndarray:
    """Encode queries with the configured dense model."""
    if not queries:
        return np.zeros((0, 0), dtype=np.float32)

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(model_name)
    return np.asarray(
        embedder.encode(
            [f"query: {text}" for text in queries],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )


def load_optional_reranker(artifact_dir: Path, manifest, disabled: bool):
    """Load the reranker only when it is enabled and available."""
    del artifact_dir
    if disabled or not manifest.reranker.get("enabled", False):
        return None, None, "cpu"

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = str(manifest.reranker.get("model_name", "")).strip()
    if not model_name:
        return None, None, "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    reranker = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = reranker.to(device)
    reranker.eval()
    return tokenizer, reranker, device


def resolve_dense_model_name(cli_model_name: str | None, manifest) -> str:
    """Prefer the bundle's dense encoder unless the caller explicitly overrides it."""
    if cli_model_name:
        return cli_model_name
    for retriever in manifest.retrievers:
        if str(retriever.get("name", "")).strip() == "dense":
            model_name = str(retriever.get("model_name", "")).strip()
            if model_name:
                return model_name
    raise ValueError("Manifest does not declare a dense retriever model_name")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    contract = DEFAULT_SUBMISSION_CONTRACT
    manifest = load_manifest(args.artifact_dir / "manifest.json")
    bundle, data_dir = resolve_competition_sources(PROJECT_ROOT, args.bundle, args.data_dir)
    data = CompetitionData(
        bundle=bundle,
        data_dir=data_dir,
    )
    split_df = data.load_csv(f"{args.split}.csv")

    try:
        candidate_citations, candidate_dense, bm25_index, rerank_documents = load_bundle_arrays(
            args.artifact_dir, manifest
        )
        query_dense = encode_queries(
            split_df["query"].tolist(),
            model_name=resolve_dense_model_name(args.dense_model, manifest),
        )
        if (
            candidate_dense.ndim != 2
            or query_dense.ndim != 2
            or candidate_dense.shape[1] != query_dense.shape[1]
        ):
            raise ValueError(
                "Dense embedding dimension mismatch between bundle candidates and encoded queries"
            )
    except (FileNotFoundError, OSError, ValueError, RuntimeError, ImportError):
        candidate_citations, candidate_dense, bm25_index, rerank_documents = fallback_lexical_plus_rules_inputs(
            split_df=split_df,
            artifact_dir=args.artifact_dir,
            manifest=manifest,
            fallback_citation=contract.fallback_citation,
        )
        query_dense = np.zeros((len(split_df), 1), dtype=np.float32)

    try:
        tokenizer, reranker, device = load_optional_reranker(
            args.artifact_dir,
            manifest,
            disabled=args.disable_reranker,
        )
    except Exception:
        tokenizer, reranker, device = None, None, "cpu"

    predictions = build_predictions(
        queries=split_df["query"].tolist(),
        query_dense=query_dense,
        candidate_citations=candidate_citations,
        candidate_dense=candidate_dense,
        bm25_index=bm25_index,
        rerank_documents=rerank_documents,
        extractor=ExplicitCitationExtractor(),
        tokenizer=tokenizer,
        reranker=reranker,
        device=device,
        dense_top_k=args.dense_top_k,
        sparse_top_k=args.sparse_top_k,
        rerank_top_k=args.rerank_top_k,
        max_predictions=contract.max_predictions,
        rrf_k=args.rrf_k,
        fallback_citation=contract.fallback_citation,
    )

    submission = pd.DataFrame(
        {
            contract.query_id_column: split_df[contract.query_id_column],
            contract.predictions_column: [contract.format_predictions(row) for row in predictions],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
