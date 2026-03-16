"""Tests for submission format validation."""

from omnilex.evaluation.scorer import Scorer, validate_submission_format


def test_validate_submission_format_rejects_too_many_citations(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "query_id,predicted_citations\nq1,"
        + ";".join(f"Art. {i} OR" for i in range(1, 25))
        + "\n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)

    assert any("18" in error for error in errors)


def test_validate_submission_format_rejects_duplicate_query_ids(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "query_id,predicted_citations\nq1,Art. 1 OR\nq1,Art. 11 OR\n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)

    assert any("duplicate" in error.lower() for error in errors)


def test_validate_submission_format_rejects_blank_citation_fragments(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "query_id,predicted_citations\nq1,Art. 1 OR;;Art. 11 OR\n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)

    assert any("blank" in error.lower() or "empty" in error.lower() for error in errors)


def test_validate_submission_format_rejects_missing_required_columns(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text("id,predictions\nq1,Art. 1 OR\n", encoding="utf-8")

    errors = validate_submission_format(submission)

    assert any("Missing required columns" in error for error in errors)


def test_validate_submission_format_rejects_null_query_id(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text("query_id,predicted_citations\n,Art. 1 OR\n", encoding="utf-8")

    errors = validate_submission_format(submission)

    assert any("query_id" in error for error in errors)


def test_validate_submission_format_rejects_rows_that_require_reformatting(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "query_id,predicted_citations\nq1, Art. 1 OR ; Art. 1 OR \n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)

    assert any("round-trip" in error.lower() or "normalized" in error.lower() for error in errors)


def test_validate_submission_format_allows_unparseable_citations_if_contract_is_satisfied(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "query_id,predicted_citations\nq1,not-a-citation\n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)

    assert errors == []


def test_scorer_load_submission_allows_extra_columns_and_reordered_columns(tmp_path):
    submission = tmp_path / "submission.csv"
    submission.write_text(
        "predicted_citations,extra,query_id\nArt. 1 OR,debug,q1\n",
        encoding="utf-8",
    )

    errors = validate_submission_format(submission)
    loaded = Scorer().load_submission(submission)

    assert errors == []
    assert loaded.loc[0, "query_id"] == "q1"
    assert loaded.loc[0, "predicted_citations"] == "Art. 1 OR"


def test_scorer_score_ignores_conflicting_extra_submission_columns(tmp_path):
    submission = tmp_path / "submission.csv"
    gold = tmp_path / "gold.csv"
    submission.write_text(
        "query_id,predicted_citations,gold_citations\nq1,Art. 1 OR,wrong-value\n",
        encoding="utf-8",
    )
    gold.write_text(
        "query_id,gold_citations\nq1,Art. 1 OR\n",
        encoding="utf-8",
    )

    scores = Scorer().score(submission, gold)

    assert scores["macro_f1"] == 1.0
    assert scores["num_queries"] == 1
