#!/usr/bin/env python3
"""Hybrid sparse+dense retrieval with reranking for Kaggle submissions."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omnilex.competition.data import CompetitionData, find_default_bundle, find_default_data_dir

DEFAULT_OUTPUT = PROJECT_ROOT / "submission_hybrid_rrf_v6.csv"
BGE_M3_NAME = "BAAI/bge-m3"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_FALLBACK = "Art. 100 Abs. 1 BGG"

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


def ensure_dependencies() -> None:
    missing: list[str] = []
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        missing.append("sentence-transformers")
    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append("transformers")
    try:
        import rank_bm25  # noqa: F401
    except ImportError:
        missing.append("rank-bm25")
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def parse_args() -> argparse.Namespace:
    default_output = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else DEFAULT_OUTPUT
    parser = argparse.ArgumentParser(description="Generate a hybrid sparse+dense+rereank submission.")
    parser.add_argument("--bundle", type=Path, help="Path to the competition zip bundle")
    parser.add_argument("--data-dir", type=Path, help="Directory containing extracted CSV files")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--dense-top-k", type=int, default=160)
    parser.add_argument("--sparse-top-k", type=int, default=160)
    parser.add_argument("--rerank-top-k", type=int, default=64)
    parser.add_argument("--max-predictions", type=int, default=18)
    parser.add_argument("--positive-query-snippets", type=int, default=3)
    parser.add_argument("--max-law-chars", type=int, default=1400)
    parser.add_argument("--max-court-chars", type=int, default=1200)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--fallback-citation", type=str, default=DEFAULT_FALLBACK)
    return parser.parse_args()


def parse_labels(raw: str) -> list[str]:
    return [part.strip() for part in str(raw).split(";") if part.strip()]


def parse_gold(series: pd.Series) -> list[list[str]]:
    return [parse_labels(value) for value in series.fillna("")]


def macro_f1(predictions: list[list[str]], gold: list[list[str]]) -> float:
    values: list[float] = []
    for pred, target in zip(predictions, gold):
        pred_set = set(pred)
        gold_set = set(target)
        if not pred_set and not gold_set:
            values.append(1.0)
            continue
        if not pred_set or not gold_set:
            values.append(0.0)
            continue
        tp = len(pred_set & gold_set)
        precision = tp / len(pred_set)
        recall = tp / len(gold_set)
        values.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return sum(values) / len(values)


def is_case_citation(citation: str) -> bool:
    return bool(re.match(r"^(?:BGE\b|\d+[A-Z]_[0-9]+/[0-9]{4})", citation))


def base_law_citation(citation: str) -> str | None:
    match = re.match(r"^(Art\.\s*\d+[a-zA-Z]*)(?:\s+Abs\.\s*\d+[a-zA-Z]*)?(?:\s+lit\.\s*[a-z])?\s+([A-Z][A-Za-z0-9.Üü]+)$", citation)
    if not match:
        return None
    article, book = match.groups()
    return f"{article} {book}"


class ExplicitCitationExtractor:
    def __init__(self) -> None:
        self.alias_to_book = BOOK_ALIASES
        allowed_books = sorted(BOOK_ALIASES, key=len, reverse=True)
        allowed_book_pattern = "|".join(re.escape(token) for token in allowed_books)
        self.article_pattern = re.compile(
            rf"Art\.?\s*(\d+[a-z]?)\s*(?:Abs\.?\s*(\d+[a-z]?))?(?:\s*lit\.?\s*[a-z])?\s+({allowed_book_pattern})\b"
        )
        self.bge_pattern = re.compile(
            r"\b(BGE\s+\d{1,3}\s+[IVX]+[a-zA-Z]?\s+\d+(?:\s+E\.\s*[\w./-]+)?)\b"
        )
        self.docket_pattern = re.compile(
            r"\b(\d+[A-Z]_[0-9]+/[0-9]{4}(?:\s+E\.\s*[\w./-]+)?)\b"
        )

    def canonical_book(self, book: str) -> str:
        return self.alias_to_book.get(book.rstrip(".,;:)"), book.rstrip(".,;:)"))

    def extract(self, query: str) -> list[str]:
        results: list[str] = []
        seen: set[str] = set()

        for article, paragraph, raw_book in self.article_pattern.findall(query):
            book = self.canonical_book(raw_book)
            candidates = []
            if paragraph:
                candidates.append(f"Art. {article} Abs. {paragraph} {book}")
            candidates.append(f"Art. {article} {book}")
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


def build_law_maps(
    laws_df: pd.DataFrame,
    max_chars: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    exact_map: dict[str, list[str]] = defaultdict(list)
    base_map: dict[str, list[str]] = defaultdict(list)
    for row in laws_df.itertuples(index=False):
        citation = str(row.citation)
        text = str(row.text)[:max_chars]
        title = str(getattr(row, "title", "") or "")
        snippet = f"{citation}. {title}. {text}"
        exact_map[citation].append(snippet)
        base = base_law_citation(citation)
        if base:
            base_map[base].append(snippet)
    return exact_map, base_map


def build_case_map(
    data: CompetitionData,
    case_citations: set[str],
    max_chars: int,
) -> dict[str, list[str]]:
    case_map: dict[str, list[str]] = defaultdict(list)
    for chunk in data.iter_csv_chunks("court_considerations.csv", chunksize=50_000):
        filtered = chunk[chunk["citation"].isin(case_citations)]
        for row in filtered.itertuples(index=False):
            citation = str(row.citation)
            if len(case_map[citation]) >= 3:
                continue
            case_map[citation].append(str(row.text)[:max_chars])
    return case_map


def build_positive_query_map(
    train_df: pd.DataFrame,
    limit_per_citation: int,
) -> dict[str, list[str]]:
    query_map: dict[str, list[str]] = defaultdict(list)
    for row in train_df.itertuples(index=False):
        labels = parse_labels(row.gold_citations)
        query_text = str(row.query)
        for citation in labels:
            bucket = query_map[citation]
            if len(bucket) < limit_per_citation:
                bucket.append(query_text)
    return query_map


def build_candidate_documents(
    candidate_citations: list[str],
    law_exact_map: dict[str, list[str]],
    law_base_map: dict[str, list[str]],
    case_map: dict[str, list[str]],
    positive_query_map: dict[str, list[str]],
) -> tuple[list[str], list[str]]:
    documents: list[str] = []
    rerank_documents: list[str] = []
    for citation in candidate_citations:
        parts = [f"citation: {citation}"]
        short_parts = [f"citation: {citation}"]
        if is_case_citation(citation):
            for snippet in case_map.get(citation, []):
                parts.append(f"court: {snippet}")
                short_parts.append(f"court: {snippet[:500]}")
        else:
            exact_snippets = law_exact_map.get(citation, [])
            if exact_snippets:
                for snippet in exact_snippets[:3]:
                    parts.append(f"law: {snippet}")
                    short_parts.append(f"law: {snippet[:500]}")
            else:
                base = base_law_citation(citation)
                if base and base in law_base_map:
                    for snippet in law_base_map[base][:4]:
                        parts.append(f"law: {snippet}")
                        short_parts.append(f"law: {snippet[:500]}")
        for query_text in positive_query_map.get(citation, []):
            parts.append(f"positive_query: {query_text}")
            short_parts.append(f"positive_query: {query_text[:300]}")
        documents.append(" ".join(parts))
        rerank_documents.append(" ".join(short_parts))
    return documents, rerank_documents


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return matrix / norms


def top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    k = min(top_k, scores.shape[0])
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    return np.asarray(scores.argsort()[-k:][::-1], dtype=np.int64)


def tokenize_for_bm25(text: str) -> list[str]:
    return [token for token in re.split(r"\W+", text.lower()) if token]


def rrf_fuse(rankings: list[np.ndarray], rrf_k: int) -> Counter[int]:
    fused: Counter[int] = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[int(idx)] += 1.0 / (rrf_k + rank + 1)
    return fused


def rerank_candidates(
    query: str,
    candidate_indices: list[int],
    rerank_documents: list[str],
    tokenizer,
    model,
    device: str,
    batch_size: int = 12,
) -> list[tuple[int, float]]:
    import torch

    pairs = [[query, rerank_documents[idx]] for idx in candidate_indices]
    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt", max_length=512)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            logits = model(**inputs, return_dict=True).logits.view(-1).float().detach().cpu().numpy()
            scores.extend(float(value) for value in logits)
    return sorted(zip(candidate_indices, scores), key=lambda item: item[1], reverse=True)


def build_predictions(
    queries: list[str],
    query_dense: np.ndarray,
    candidate_citations: list[str],
    candidate_dense: np.ndarray,
    bm25_index,
    rerank_documents: list[str],
    extractor: ExplicitCitationExtractor,
    tokenizer,
    reranker,
    device: str,
    dense_top_k: int,
    sparse_top_k: int,
    rerank_top_k: int,
    max_predictions: int,
    rrf_k: int,
    fallback_citation: str,
) -> list[list[str]]:
    predictions: list[list[str]] = []
    for query, dense_vec in zip(queries, query_dense):
        dense_scores = np.asarray(candidate_dense @ dense_vec, dtype=np.float32)
        sparse_scores = np.asarray(bm25_index.get_scores(tokenize_for_bm25(query)), dtype=np.float32)

        fused = rrf_fuse(
            rankings=[
                top_indices(dense_scores, dense_top_k),
                top_indices(sparse_scores, sparse_top_k),
            ],
            rrf_k=rrf_k,
        )
        candidate_pool = [idx for idx, _ in fused.most_common(rerank_top_k)]
        reranked = rerank_candidates(
            query=query,
            candidate_indices=candidate_pool,
            rerank_documents=rerank_documents,
            tokenizer=tokenizer,
            model=reranker,
            device=device,
        )

        scores: Counter[str] = Counter()
        explicit = extractor.extract(query)
        explicit_set = set(explicit)
        for citation in explicit:
            scores[citation] += 8.0 if is_case_citation(citation) else 6.0

        for rank, (idx, score) in enumerate(reranked):
            citation = candidate_citations[idx]
            value = float(score) + 0.3 * fused[idx]
            if is_case_citation(citation):
                value *= 0.95
            value += 1.0 / (rank + 1)
            scores[citation] += value

        for rank, idx in enumerate(top_indices(dense_scores, 20)):
            scores[candidate_citations[idx]] += 0.15 / (rank + 1)
        for rank, idx in enumerate(top_indices(sparse_scores, 20)):
            scores[candidate_citations[idx]] += 0.15 / (rank + 1)

        final: list[str] = []
        seen: set[str] = set()
        for citation, _ in scores.most_common(max_predictions * 3):
            if citation not in seen:
                final.append(citation)
                seen.add(citation)
            if len(final) >= max_predictions:
                break

        if not final and fallback_citation:
            final = [fallback_citation]
        elif explicit and explicit_set.isdisjoint(final):
            final = explicit[:1] + final[:-1]

        predictions.append(final)
    return predictions


def main() -> None:
    args = parse_args()
    ensure_dependencies()

    import torch
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data = CompetitionData(
        args.bundle or find_default_bundle(PROJECT_ROOT),
        args.data_dir or find_default_data_dir(PROJECT_ROOT),
    )
    train_df = data.load_csv("train.csv")
    split_df = data.load_csv(f"{args.split}.csv")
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
    candidate_docs, rerank_documents = build_candidate_documents(
        candidate_citations=candidate_citations,
        law_exact_map=law_exact_map,
        law_base_map=law_base_map,
        case_map=case_map,
        positive_query_map=positive_query_map,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(BGE_M3_NAME, device=device)
    candidate_dense = normalize_rows(
        np.asarray(
            embedder.encode(
                [f"passage: {text}" for text in candidate_docs],
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
    )
    query_dense = normalize_rows(
        np.asarray(
            embedder.encode(
                [f"query: {text}" for text in split_df["query"].tolist()],
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
    )
    bm25_index = BM25Okapi([tokenize_for_bm25(text) for text in candidate_docs])

    tokenizer = AutoTokenizer.from_pretrained(RERANKER_NAME)
    reranker = AutoModelForSequenceClassification.from_pretrained(RERANKER_NAME)
    reranker = reranker.to(device)
    reranker.eval()

    extractor = ExplicitCitationExtractor()
    predictions = build_predictions(
        queries=split_df["query"].tolist(),
        query_dense=query_dense,
        candidate_citations=candidate_citations,
        candidate_dense=candidate_dense,
        bm25_index=bm25_index,
        rerank_documents=rerank_documents,
        extractor=extractor,
        tokenizer=tokenizer,
        reranker=reranker,
        device=device,
        dense_top_k=args.dense_top_k,
        sparse_top_k=args.sparse_top_k,
        rerank_top_k=args.rerank_top_k,
        max_predictions=args.max_predictions,
        rrf_k=args.rrf_k,
        fallback_citation=args.fallback_citation,
    )

    submission = pd.DataFrame(
        {
            "query_id": split_df["query_id"],
            "predicted_citations": [";".join(items) for items in predictions],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission)} rows to {args.output}")
    print(f"Candidate citations: {len(candidate_citations)}")
    print(f"Case candidates with court text: {sum(1 for c in case_citations if c in case_map)}")

    if args.split == "val" and "gold_citations" in split_df.columns:
        score = macro_f1(predictions, parse_gold(split_df["gold_citations"]))
        print(f"Validation macro_f1: {score:.4f}")


if __name__ == "__main__":
    main()
