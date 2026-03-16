"""Shared competition submission contract."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubmissionContract:
    """Rules for submission formatting shared across local and Kaggle flows."""

    query_id_column: str = "query_id"
    predictions_column: str = "predicted_citations"
    separator: str = ";"
    max_predictions: int = 18
    fallback_citation: str = "Art. 100 Abs. 1 BGG"
    bundle_format_version: str = "1"
    artifact_path_keys: tuple[str, ...] = (
        "candidate_citations",
        "candidate_dense",
        "candidate_docs",
        "bm25_index",
    )

    def format_predictions(self, citations: list[str]) -> str:
        """Normalize, deduplicate, and truncate prediction rows."""
        seen: set[str] = set()
        ordered: list[str] = []

        for citation in citations:
            cleaned = citation.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
            if len(ordered) >= self.max_predictions:
                break

        if not ordered:
            ordered = [self.fallback_citation]

        return self.separator.join(ordered)


DEFAULT_SUBMISSION_CONTRACT = SubmissionContract()
