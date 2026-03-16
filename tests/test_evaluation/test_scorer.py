"""Tests for submission format validation."""

from omnilex.evaluation.scorer import validate_submission_format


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
