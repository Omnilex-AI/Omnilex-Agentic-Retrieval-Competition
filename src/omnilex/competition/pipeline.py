"""Shared retrieval helpers for the competition pipeline."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..retrieval.bm25_index import BM25Index


@dataclass(frozen=True)
class CandidateScore:
    """Score bundle for a candidate citation after retrieval and reranking."""

    citation: str
    fused_score: float
    rerank_score: float
    source_count: int
    explicit_match: bool


def parse_labels(raw: str) -> list[str]:
    """Split a semicolon-delimited citation field into normalized labels."""
    return [part.strip() for part in str(raw).split(";") if part.strip()]


def is_case_citation(citation: str) -> bool:
    return bool(re.match(r"^(?:BGE\b|\d+[A-Z]_[0-9]+/[0-9]{4})", citation))


def base_law_citation(citation: str) -> str | None:
    match = re.match(
        r"^(Art\.\s*\d+[a-zA-Z]*)(?:\s+Abs\.\s*\d+[a-zA-Z]*)?(?:\s+lit\.\s*[a-z])?\s+([A-Z][A-Za-z0-9.Üü]+)$",
        citation,
    )
    if not match:
        return None
    article, book = match.groups()
    return f"{article} {book}"


def build_law_maps(
    laws_df: pd.DataFrame,
    max_chars: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build exact and base-law lookup snippets from the law corpus."""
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
    data,
    case_citations: set[str],
    max_chars: int,
) -> dict[str, list[str]]:
    """Collect short court consideration snippets for cited cases."""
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
    """Store a small set of positive training queries per citation."""
    query_map: dict[str, list[str]] = defaultdict(list)
    for row in train_df.itertuples(index=False):
        labels = parse_labels(row.gold_citations)
        query_text = str(row.query)
        for citation in labels:
            bucket = query_map[citation]
            if len(bucket) < limit_per_citation:
                bucket.append(query_text)
    return query_map


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize a dense embedding matrix row-wise."""
    if matrix.size == 0:
        return matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return (matrix / norms).astype(np.float32, copy=False)


def build_candidate_documents(
    candidate_citations: list[str],
    law_exact_map: dict[str, list[str]],
    law_base_map: dict[str, list[str]],
    case_map: dict[str, list[str]],
    positive_query_map: dict[str, list[str]],
) -> tuple[list[str], list[str]]:
    """Build retrieval and rerank documents for each candidate citation."""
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


def top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Return top-k indices in descending score order."""
    k = min(top_k, scores.shape[0])
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    return np.asarray(scores.argsort()[-k:][::-1], dtype=np.int64)


def rrf_fuse(rankings: list[list[int] | np.ndarray], rrf_k: int) -> Counter[int]:
    """Fuse ranked lists with reciprocal-rank fusion."""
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
    """Rerank pooled candidates with a cross-encoder model."""
    if not candidate_indices:
        return []
    if tokenizer is None or model is None:
        return [(idx, float(len(candidate_indices) - rank)) for rank, idx in enumerate(candidate_indices)]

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


def finalize_predictions(
    candidate_scores: list[CandidateScore],
    explicit_citations: list[str] | None = None,
    max_predictions: int = 18,
    fallback_citation: str = "",
) -> list[str]:
    """Produce stable, deduplicated final predictions."""
    explicit_citations = explicit_citations or []
    best_scores: dict[str, CandidateScore] = {}
    for candidate in candidate_scores:
        current = best_scores.get(candidate.citation)
        if current is None or _candidate_sort_key(candidate) > _candidate_sort_key(current):
            best_scores[candidate.citation] = candidate

    ordered = [
        candidate.citation
        for candidate in sorted(
            best_scores.values(),
            key=lambda item: (
                -item.rerank_score,
                -item.fused_score,
                -item.source_count,
                -int(item.explicit_match),
                item.citation,
            ),
        )
    ]

    if not ordered:
        return [fallback_citation] if fallback_citation else []

    if explicit_citations and set(explicit_citations).isdisjoint(ordered):
        ordered = [explicit_citations[0], *ordered]

    final: list[str] = []
    seen: set[str] = set()
    for citation in ordered:
        if citation in seen:
            continue
        seen.add(citation)
        final.append(citation)
        if len(final) >= max_predictions:
            break

    if not final and fallback_citation:
        return [fallback_citation]
    return final


def fallback_lexical_plus_rules_inputs(
    split_df: pd.DataFrame,
    artifact_dir,
    manifest,
    fallback_citation: str,
):
    """Return a deterministic, minimal candidate bundle when dense assets fail."""
    del split_df, artifact_dir, manifest

    candidate_citations = [fallback_citation]
    candidate_dense = np.zeros((1, 1), dtype=np.float32)
    retrieval_document = f"citation: {fallback_citation}"
    bm25_index = BM25Index([{"citation": fallback_citation, "text": retrieval_document}])
    rerank_documents = [retrieval_document]
    return candidate_citations, candidate_dense, bm25_index, rerank_documents


def build_predictions(
    queries: list[str],
    query_dense: np.ndarray,
    candidate_citations: list[str],
    candidate_dense: np.ndarray,
    bm25_index,
    rerank_documents: list[str],
    extractor,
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
    """Run dense+sparse retrieval, reranking, and final prediction shaping."""
    predictions: list[list[str]] = []
    for query, dense_vec in zip(queries, query_dense):
        dense_scores = np.asarray(candidate_dense @ dense_vec, dtype=np.float32)
        dense_ranking = top_indices(dense_scores, dense_top_k)
        sparse_scores = np.asarray(bm25_index.get_scores(query), dtype=np.float32)
        sparse_ranking = top_indices(sparse_scores, sparse_top_k)

        fused = rrf_fuse([dense_ranking, sparse_ranking], rrf_k)
        candidate_pool = [idx for idx, _ in fused.most_common(rerank_top_k)]
        reranked = rerank_candidates(query, candidate_pool, rerank_documents, tokenizer, reranker, device)
        explicit = extractor.extract(query)
        explicit_set = set(explicit)
        dense_top = set(dense_ranking.tolist())
        sparse_top = set(sparse_ranking.tolist())
        scored_candidates = [
            CandidateScore(
                citation=candidate_citations[idx],
                fused_score=float(fused[idx]),
                rerank_score=float(score),
                source_count=int(idx in dense_top) + int(idx in sparse_top),
                explicit_match=candidate_citations[idx] in explicit_set,
            )
            for idx, score in reranked
        ]
        predictions.append(
            finalize_predictions(
                candidate_scores=scored_candidates,
                explicit_citations=explicit,
                max_predictions=max_predictions,
                fallback_citation=fallback_citation,
            )
        )
    return predictions


def _candidate_sort_key(candidate: CandidateScore) -> tuple[float, float, int, int, str]:
    return (
        candidate.rerank_score,
        candidate.fused_score,
        candidate.source_count,
        int(candidate.explicit_match),
        candidate.citation,
    )
