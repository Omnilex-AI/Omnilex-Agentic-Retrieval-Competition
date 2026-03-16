"""Tests for BM25 score access used by the competition pipeline."""

from omnilex.retrieval.bm25_index import BM25Index


def test_get_scores_returns_dense_score_vector(sample_laws_corpus):
    index = BM25Index(sample_laws_corpus)

    scores = index.get_scores("contract")

    assert len(scores) == len(sample_laws_corpus)
