"""Tests for extracted competition retrieval pipeline helpers."""

from collections import Counter

from omnilex.competition.pipeline import CandidateScore, finalize_predictions, rrf_fuse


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
