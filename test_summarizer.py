"""Tests for summarizer.py: the offline fallback works without a key, and nothing crashes.

No test here calls the real API: fake clients stand in for Claude, so the tests
are free, fast and work without internet.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

import summarizer
from summarizer import AI_MODE, OFFLINE_MODE, summarize_pain_points, top_keywords


@pytest.fixture
def reviews_df():
    """A tiny scored table: Brand X has negative reviews about the battery and screen."""
    return pd.DataFrame(
        {
            "brand": ["Brand X"] * 4 + ["Brand Y"],
            "review_text": [
                "The battery life is awful and the screen cracked.",
                "Battery life is terrible, the screen flickers.",
                "Not working after a week, battery life is bad.",
                "Love it, great camera.",
                "Bad phone.",
            ],
            "compound": [-0.6, -0.5, -0.4, 0.8, -0.5],
            "label": ["Negative", "Negative", "Negative", "Positive", "Negative"],
        }
    )


@pytest.fixture
def no_api_key(monkeypatch):
    """Make sure no key is found (env var removed, secrets lookup disabled)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(summarizer, "get_api_key", lambda: None)


def fake_client(reply_text=None, error=None):
    """A stand-in for anthropic.Anthropic() that returns a canned reply or raises."""
    def create(**kwargs):
        if error:
            raise error
        block = SimpleNamespace(type="text", text=reply_text)
        return SimpleNamespace(stop_reason="end_turn", content=[block])
    return SimpleNamespace(messages=SimpleNamespace(create=create))


# --- Fallback without a key ---

def test_fallback_works_without_api_key(reviews_df, no_api_key):
    result = summarize_pain_points(reviews_df, "Brand X")

    assert result["mode"] == OFFLINE_MODE
    assert "No API key" in result["reason"]
    assert result["review_count"] == 3          # only Brand X's Negative reviews
    assert any("battery life" in point for point in result["points"])


def test_get_api_key_reads_environment_variable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    assert summarizer.get_api_key() == "sk-test-not-real"


# --- Fallback when the API fails ---

@pytest.mark.parametrize("error", [TimeoutError("slow"), ConnectionError("offline"), RuntimeError("boom")])
def test_fallback_when_api_call_fails(reviews_df, error):
    result = summarize_pain_points(reviews_df, "Brand X", client=fake_client(error=error))

    assert result["mode"] == OFFLINE_MODE
    assert type(error).__name__ in result["reason"]
    assert result["points"]                     # keywords were still produced


def test_ai_mode_when_api_works(reviews_df):
    reply = "- Battery drains fast\n- Screen cracks\n- Stops working\n- Flickering\n- Poor value"
    result = summarize_pain_points(reviews_df, "Brand X", client=fake_client(reply_text=reply))

    assert result["mode"] == AI_MODE
    assert result["points"][0] == "Battery drains fast"
    assert len(result["points"]) == 5
    assert result["reason"] is None


# --- Never crashes ---

def test_brand_with_no_negative_reviews(reviews_df, no_api_key):
    result = summarize_pain_points(reviews_df, "Unknown Brand")
    assert result["points"] == []
    assert result["review_count"] == 0


def test_broken_table_does_not_crash(no_api_key):
    result = summarize_pain_points(pd.DataFrame({"wrong": [1, 2]}), "Brand X")
    assert result["mode"] == OFFLINE_MODE
    assert result["points"] == []


# --- Keyword analysis details ---

def test_keywords_skip_stopwords_and_brand_name():
    phrases, words = top_keywords(["The Acme battery is the worst", "Acme battery died"], brand="Acme")
    word_list = [w for w, _ in words]
    assert "battery" in word_list
    assert "the" not in word_list and "acme" not in word_list


def test_keywords_count_reviews_not_repeats():
    # One review repeating "battery" 5 times still counts as 1 review
    _, words = top_keywords(["battery battery battery battery battery", "screen broke"])
    assert dict(words)["battery"] == 1


def test_negation_is_kept_in_phrases():
    phrases, _ = top_keywords(["It is not charging at all", "Sadly not charging anymore"])
    assert ("not charging", 2) in phrases
