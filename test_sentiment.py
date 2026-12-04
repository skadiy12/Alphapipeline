"""Tests for sentiment.py: labeling thresholds and safe handling of bad input."""

import math

import pandas as pd
import pytest

from sentiment import add_sentiment, label_score, score_text


# --- Labeling thresholds: >= 0.05 Positive, <= -0.05 Negative, otherwise Neutral ---

@pytest.mark.parametrize(
    "compound, expected",
    [
        (1.0, "Positive"),
        (0.05, "Positive"),     # exactly on the boundary counts as Positive
        (0.0499, "Neutral"),    # just below the boundary
        (0.0, "Neutral"),
        (-0.0499, "Neutral"),
        (-0.05, "Negative"),    # exactly on the boundary counts as Negative
        (-1.0, "Negative"),
    ],
)
def test_label_thresholds(compound, expected):
    assert label_score(compound) == expected


# --- Scoring real text ---

def test_clearly_positive_text_scores_positive():
    assert score_text("I love this phone, the battery is amazing!") >= 0.05


def test_clearly_negative_text_scores_negative():
    assert score_text("Terrible phone, it broke after a week.") <= -0.05


def test_score_is_between_minus_one_and_one():
    score = score_text("Best phone ever!!! Absolutely fantastic, wonderful, perfect!")
    assert -1.0 <= score <= 1.0


# --- Empty or missing text must never crash ---

@pytest.mark.parametrize("bad_input", [None, "", "   ", math.nan, 123])
def test_missing_or_empty_text_is_neutral(bad_input):
    assert score_text(bad_input) == 0.0
    assert label_score(score_text(bad_input)) == "Neutral"


# --- DataFrame helper ---

def test_add_sentiment_adds_columns_without_changing_original():
    original = pd.DataFrame({"review_text": ["Great phone", "Awful phone", None]})
    scored = add_sentiment(original)

    assert {"compound", "label"} <= set(scored.columns)
    assert list(scored["label"]) == ["Positive", "Negative", "Neutral"]
    assert "compound" not in original.columns  # the input table was left untouched
