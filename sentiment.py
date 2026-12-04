"""Sentiment scoring with VADER.

VADER is a rule-based model built for short, informal text like reviews and tweets.
It needs no training data and runs offline, which keeps the project simple and free.
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Standard thresholds recommended by VADER's authors
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05

# Create the analyzer once and reuse it (it loads a word list, so this saves time)
_analyzer = SentimentIntensityAnalyzer()


def score_text(text):
    """Return VADER's compound score from -1 (very negative) to +1 (very positive).

    Empty or missing text (None, NaN, "") gets 0.0, which counts as Neutral,
    so one bad row can never crash the app.
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0
    return _analyzer.polarity_scores(text)["compound"]


def label_score(compound):
    """Turn a compound score into Positive / Neutral / Negative."""
    if compound >= POSITIVE_THRESHOLD:
        return "Positive"
    if compound <= NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def add_sentiment(df, text_column="review_text"):
    """Return a copy of df with 'compound' and 'label' columns added.

    We copy so the original DataFrame is left unchanged (safer with Streamlit caching).
    """
    df = df.copy()
    df["compound"] = df[text_column].apply(score_text)
    df["label"] = df["compound"].apply(label_score)
    return df


if __name__ == "__main__":
    # Quick manual check: python sentiment.py
    examples = ["I love this phone, the battery is amazing!", "It is a phone.", "Terrible, it broke in a week.", None]
    for text in examples:
        score = score_text(text)
        print(f"{score:+.3f}  {label_score(score):8}  {text!r}")
    print(add_sentiment(pd.DataFrame({"review_text": examples})))
