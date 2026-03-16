"""Tests for submission contract behavior."""

from omnilex.competition.contracts import SubmissionContract


def test_format_predictions_uses_fallback_for_empty_rows():
    contract = SubmissionContract()

    assert contract.format_predictions([]) == "Art. 100 Abs. 1 BGG"


def test_format_predictions_caps_length_and_deduplicates():
    contract = SubmissionContract(max_predictions=3)

    row = contract.format_predictions(
        ["Art. 1 OR", "Art. 1 OR", "Art. 11 OR", "BGE 119 II 449 E. 3.4"]
    )

    assert row == "Art. 1 OR;Art. 11 OR;BGE 119 II 449 E. 3.4"
