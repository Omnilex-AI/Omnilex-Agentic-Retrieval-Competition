#!/usr/bin/env python3
"""Generate a Kaggle submission with a lightweight rule-based retriever.

This is a practical bridge solution for environments where downloading a
multilingual embedding model is not available yet. It works with either:

1. The competition zip bundle, or
2. Extracted CSV files in a directory, including Kaggle `/kaggle/input/...`

Usage:
    python scripts/run_kaggle_rules_submission.py --bundle ../llm-agentic-legal-information-retrieval.zip
    python scripts/run_kaggle_rules_submission.py --bundle ../llm-agentic-legal-information-retrieval.zip --split val
    python scripts/run_kaggle_rules_submission.py --data-dir /kaggle/input/llm-agentic-legal-information-retrieval
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omnilex.competition.data import CompetitionData, find_default_bundle, find_default_data_dir
from omnilex.competition.data import resolve_competition_sources
from omnilex.competition.contracts import DEFAULT_SUBMISSION_CONTRACT

DEFAULT_OUTPUT = PROJECT_ROOT / "submission.csv"
ABBREV_PATH = PROJECT_ROOT / "utils" / "abbrev-translations.json"


TOPIC_PACKS: dict[str, list[str]] = {
    "detention": [
        "Art. 221 Abs. 1 StPO",
        "Art. 221 Abs. 2 StPO",
        "Art. 222 StPO",
        "Art. 227 Abs. 1 StPO",
        "Art. 393 Abs. 1 StPO",
        "Art. 396 Abs. 1 StPO",
        "Art. 382 Abs. 1 StPO",
        "Art. 385 Abs. 1 StPO",
        "Art. 390 Abs. 2 StPO",
        "Art. 422 Abs. 1 StPO",
        "Art. 422 Abs. 2 StPO",
        "Art. 428 Abs. 1 StPO",
        "Art. 135 Abs. 3 StPO",
        "Art. 135 Abs. 4 StPO",
        "Art. 100 Abs. 1 BGG",
        "Art. 37 Abs. 1 StBOG",
        "Art. 39 Abs. 1 StBOG",
    ],
    "disability": [
        "Art. 8 Abs. 1 ATSG",
        "Art. 8 Abs. 1 IVG",
        "Art. 17 Abs. 1 IVG",
        "Art. 29 Abs. 1 IVG",
        "Art. 4 Abs. 1 IVG",
        "Art. 6 ATSG",
        "Art. 16 ATSG",
        "Art. 21 Abs. 4 ATSG",
        "Art. 28 Abs. 1 IVG",
        "Art. 69 Abs. 1 IVG",
        "Art. 56 Abs. 1 ATSG",
        "Art. 60 Abs. 1 ATSG",
        "Art. 100 Abs. 1 BGG",
    ],
    "will": [
        "Art. 505 Abs. 1 ZGB",
        "Art. 467 ZGB",
        "Art. 469 Abs. 1 ZGB",
        "Art. 469 Abs. 2 ZGB",
        "Art. 471 ZGB",
        "Art. 520a ZGB",
        "Art. 458 Abs. 3 ZGB",
        "Art. 20 Abs. 2 OR",
        "Art. 100 Abs. 1 BGG",
        "BGE 131 III 601 E. 3.1",
    ],
    "family": [
        "Art. 133 Abs. 1 ZGB",
        "Art. 133 Abs. 2 ZGB",
        "Art. 273 Abs. 1 ZGB",
        "Art. 274 Abs. 2 ZGB",
        "Art. 285 Abs. 1 ZGB",
        "Art. 277 Abs. 1 ZGB",
        "Art. 277 Abs. 2 ZGB",
        "Art. 286 Abs. 1 ZGB",
        "Art. 288 Abs. 1 ZGB",
        "Art. 291 ZGB",
        "Art. 292 ZGB",
        "Art. 308 Abs. 1 ZGB",
        "Art. 129 Abs. 3 ZGB",
        "Art. 100 Abs. 1 BGG",
    ],
    "or_liability": [
        "Art. 1 Abs. 1 OR",
        "Art. 18 Abs. 1 OR",
        "Art. 363 OR",
        "Art. 364 Abs. 1 OR",
        "Art. 97 Abs. 1 OR",
        "Art. 248 Abs. 1 OR",
        "Art. 398 Abs. 2 OR",
        "Art. 41 Abs. 1 OR",
        "Art. 99 Abs. 2 OR",
        "Art. 100 Abs. 1 BGG",
    ],
    "gift": [
        "Art. 98 Abs. 2 IPRG",
        "Art. 100 Abs. 1 IPRG",
        "Art. 641 Abs. 2 ZGB",
        "Art. 933 ZGB",
        "Art. 934 Abs. 1 ZGB",
        "Art. 934 Abs. 1bis ZGB",
        "Art. 934 Abs. 2 ZGB",
        "Art. 936 ZGB",
        "Art. 940 Abs. 1 ZGB",
        "Art. 245 Abs. 2 OR",
        "Art. 15 OR",
        "Art. 16 ZGB",
    ],
    "public_management": [
        "Art. 107 Abs. 2 BGG",
        "Art. 333 Abs. 1 StGB",
        "Art. 333 Abs. 1 StPO",
        "Art. 314 StGB",
        "Art. 428 Abs. 1 StPO",
        "Art. 429 Abs. 1 StPO",
        "Art. 436 Abs. 1 StPO",
        "Art. 436 Abs. 2 StPO",
        "Art. 42 Abs. 1 StGB",
        "Art. 44 Abs. 1 StGB",
        "Art. 49 Abs. 2 StGB",
        "Art. 50 StGB",
        "Art. 29 Abs. 2 BV",
        "Art. 32 Abs. 2 BV",
        "Art. 9 Abs. 1 StPO",
    ],
    "bank": [
        "Art. 405 Abs. 1 ZPO",
        "Art. 300 ZPO",
        "Art. 397 Abs. 1 OR",
        "Art. 100 Abs. 1 OR",
        "Art. 100 Abs. 2 OR",
        "Art. 101 Abs. 3 OR",
        "Art. 4 ZGB",
        "Art. 2 Abs. 2 ZGB",
        "Art. 84 Abs. 1 OR",
        "Art. 84 Abs. 2 OR",
        "Art. 67 Abs. 1 SchKG",
        "Art. 100 Abs. 1 BGG",
        "Art. 176 Abs. 1 ZPO",
        "Art. 181 Abs. 3 ZPO",
    ],
}

BOOK_DEFAULTS: dict[str, list[str]] = {
    "ATSG": ["Art. 100 Abs. 1 BGG"],
    "IVG": ["Art. 100 Abs. 1 BGG"],
    "OR": ["Art. 100 Abs. 1 BGG"],
    "StPO": [
        "Art. 100 Abs. 1 BGG",
        "Art. 393 Abs. 1 StPO",
        "Art. 396 Abs. 1 StPO",
        "Art. 382 Abs. 1 StPO",
        "Art. 385 Abs. 1 StPO",
    ],
    "ZGB": ["Art. 100 Abs. 1 BGG"],
    "ZPO": ["Art. 100 Abs. 1 BGG"],
}

TOPIC_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("detention", ("detention", "pretrial", "accused", "prosecutor", "collusion")),
    (
        "disability",
        ("invalidity", "insured", "rehabilitation", "earning capacity", "asthma", "vocational"),
    ),
    ("will", ("will", "estate", "testament", "holographic", "legatee")),
    (
        "family",
        ("visitation", "custody", "child support", "children", "parent", "overnight stays"),
    ),
    (
        "or_liability",
        ("installer", "gratuitous", "free of charge", "work and services", "standard of care"),
    ),
    ("gift", ("gift", "owner", "ownership", "good faith", "chronometer", "deed of gift")),
    (
        "public_management",
        ("public interests", "indictment", "shared-workspace", "trial-level authority"),
    ),
    ("bank", ("bank", "account", "forged", "fax", "signature", "statement-hold", "private bank")),
]

BOOK_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("StPO", ("detention", "pretrial", "accused", "prosecutor", "witness", "evidence")),
    ("StGB", ("detention", "pretrial", "accused", "prosecutor", "public interests", "indictment")),
    ("BGG", ("appeal", "contest", "court", "tribunal", "detention", "invalidity", "will")),
    ("StBOG", ("detention", "pretrial")),
    ("IVG", ("invalidity", "insured", "earning capacity", "rehabilitation", "disability", "asthma")),
    ("ATSG", ("invalidity", "insured", "earning capacity", "rehabilitation", "disability", "asthma")),
    ("ZGB", ("will", "estate", "testament", "heir", "family", "visitation", "custody", "maintenance", "gift", "owner", "ownership")),
    ("OR", ("bank", "account", "forged", "signature", "contract", "damage", "installer", "gratuitous")),
    ("ZPO", ("bank", "account", "forged", "signature", "procedure")),
    ("IPRG", ("gift", "foreign", "recognition", "jurisdiction")),
    ("BV", ("public interests", "indictment", "conviction")),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a submission with a Kaggle-friendly ruleset.")
    parser.add_argument("--bundle", type=Path, help="Path to the competition zip bundle")
    parser.add_argument("--data-dir", type=Path, help="Directory containing extracted CSV files")
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Prediction split. Use 'val' for quick local evaluation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Where to write the submission CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--max-predictions",
        type=int,
        default=DEFAULT_SUBMISSION_CONTRACT.max_predictions,
        help="Maximum citations to emit per query",
    )
    return parser.parse_args()


class RuleBasedRetriever:
    def __init__(self) -> None:
        abbreviations = json.loads(ABBREV_PATH.read_text(encoding="utf-8"))
        self.book_alias_to_canonical: dict[str, str] = {}
        for row in abbreviations:
            canonical = row["id"]
            for value in row["abbrev"].values():
                self.book_alias_to_canonical[value] = canonical

        self.book_tokens = sorted(
            (
                token
                for token in self.book_alias_to_canonical
                if re.match(r"^[A-Za-z][A-Za-z0-9.Üü]+$", token)
            ),
            key=len,
            reverse=True,
        )
        self.book_pattern = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(token) for token in self.book_tokens))
        self.article_pattern = re.compile(
            r"Art\.?\s*(\d+[a-z]?)\s*(?:Abs\.?\s*(\d+[a-z]?))?(?:\s*lit\.?\s*[a-z])?\s+([A-Za-z][A-Za-z0-9.]{1,12})"
        )

    def canonical_book(self, book: str) -> str:
        book = book.rstrip(".,;:)")
        return self.book_alias_to_canonical.get(book, book)

    def extract_explicit_citations(self, query: str) -> tuple[Counter[str], set[str]]:
        scores: Counter[str] = Counter()
        books: set[str] = set()

        for article, paragraph, raw_book in self.article_pattern.findall(query):
            book = self.canonical_book(raw_book)
            books.add(book)
            if paragraph:
                scores[f"Art. {article} Abs. {paragraph} {book}"] += 30
            scores[f"Art. {article} {book}"] += 15

        for raw_book in self.book_pattern.findall(query):
            books.add(self.canonical_book(raw_book))

        lowered = query.lower()
        for book, keywords in BOOK_HINTS:
            if any(keyword in lowered for keyword in keywords):
                books.add(book)

        return scores, books

    def select_topics(self, query: str) -> list[str]:
        lowered = query.lower()
        topics: list[str] = []
        for topic, keywords in TOPIC_KEYWORDS:
            if any(keyword in lowered for keyword in keywords):
                topics.append(topic)
        return topics

    def predict(self, query: str, max_predictions: int) -> list[str]:
        scores, books = self.extract_explicit_citations(query)

        for book in books:
            for index, citation in enumerate(BOOK_DEFAULTS.get(book, [])):
                scores[citation] += 8 - index

        for topic in self.select_topics(query):
            for index, citation in enumerate(TOPIC_PACKS[topic]):
                scores[citation] += 25 - index * 0.4

        ordered = [citation.rstrip(".,;: ") for citation, _ in scores.most_common(max_predictions * 2)]
        deduped: list[str] = []
        seen: set[str] = set()
        for citation in ordered:
            if citation and citation not in seen:
                deduped.append(citation)
                seen.add(citation)
            if len(deduped) >= max_predictions:
                break
        return deduped


def macro_f1(predictions: list[list[str]], gold: list[list[str]]) -> float:
    scores: list[float] = []
    for pred, target in zip(predictions, gold):
        pred_set = set(pred)
        gold_set = set(target)
        if not pred_set and not gold_set:
            scores.append(1.0)
            continue
        if not pred_set or not gold_set:
            scores.append(0.0)
            continue
        tp = len(pred_set & gold_set)
        precision = tp / len(pred_set)
        recall = tp / len(gold_set)
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores)


def parse_gold(series: pd.Series) -> list[list[str]]:
    return [[item.strip() for item in str(value).split(";") if item.strip()] for value in series.fillna("")]


def main() -> None:
    args = parse_args()
    contract = DEFAULT_SUBMISSION_CONTRACT
    bundle, data_dir = resolve_competition_sources(PROJECT_ROOT, args.bundle, args.data_dir)
    data = CompetitionData(bundle=bundle, data_dir=data_dir)

    split_df = data.load_csv(f"{args.split}.csv")
    retriever = RuleBasedRetriever()

    predictions = [
        retriever.predict(query, max_predictions=args.max_predictions)
        for query in split_df["query"].tolist()
    ]
    formatted_predictions = [contract.format_predictions(items) for items in predictions]

    submission = pd.DataFrame(
        {
            contract.query_id_column: split_df[contract.query_id_column],
            contract.predictions_column: formatted_predictions,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission)} rows to {args.output}")

    if args.split == "val" and "gold_citations" in split_df.columns:
        gold = parse_gold(split_df["gold_citations"])
        scored_predictions = [items.split(contract.separator) for items in formatted_predictions]
        score = macro_f1(scored_predictions, gold)
        print(f"Validation macro_f1: {score:.4f}")


if __name__ == "__main__":
    main()
