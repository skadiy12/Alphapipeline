"""AlphaPipeline: brand sentiment & competitor dashboard (Streamlit app).

Run with:  streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from sentiment import add_sentiment, label_score, score_text
from summarizer import AI_MODE, summarize_pain_points

# Paths are relative to this file, so the app works no matter where it's launched from
DATA_DIR = Path(__file__).parent / "data"
REAL_DATA = DATA_DIR / "reviews.csv"
SAMPLE_DATA = DATA_DIR / "sample_reviews.csv"

# Sentiment colors: blue = good, red = bad, gray = neither (a colorblind-safe pairing)
LABEL_ORDER = ["Positive", "Neutral", "Negative"]
LABEL_COLORS = {"Positive": "#257de0", "Neutral": "#a3a3a3", "Negative": "#ec4647"}

# Brand colors are assigned in a fixed order, so a brand keeps its color when others are filtered out
BRAND_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Uploaded CSVs must have review text; brand and rating are nice to have
REQUIRED_UPLOAD_COLUMNS = ["review_text"]
MAX_UPLOAD_ROWS = 10_000  # keeps scoring fast and protects the free hosting tier


# ---------- Data ----------

def choose_data_file():
    """Prefer the real dataset; fall back to the fake sample so the app always runs."""
    if REAL_DATA.exists():
        return REAL_DATA, False
    return SAMPLE_DATA, True


@st.cache_data
def load_and_score(path):
    """Read the CSV and add sentiment columns.

    st.cache_data remembers the result, so Streamlit doesn't re-read and re-score
    every review each time the user clicks a filter (Streamlit reruns the whole script).
    """
    df = pd.read_csv(path)
    if "date" in df.columns:
        # errors="coerce" turns bad or empty dates into NaT instead of crashing
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return add_sentiment(df)


# ---------- Page sections ----------

def sidebar_brand_filter(df):
    """Let the user pick which brands to include (all selected by default)."""
    st.sidebar.header("Filters")
    brands = sorted(df["brand"].unique())
    return st.sidebar.multiselect("Brands", brands, default=brands)


def show_kpis(df):
    """Four headline numbers across the top of the page."""
    total = len(df)
    pct_positive = (df["label"] == "Positive").mean() * 100
    pct_negative = (df["label"] == "Negative").mean() * 100
    avg_score = df["compound"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total reviews", f"{total:,}")
    col2.metric("% Positive", f"{pct_positive:.1f}%")
    col3.metric("% Negative", f"{pct_negative:.1f}%")
    col4.metric("Avg sentiment score", f"{avg_score:+.3f}", help="VADER compound score, -1 to +1")


def show_review_table(df):
    """All reviews with their scores, so users can check the labels themselves."""
    st.subheader("Reviews")
    columns = ["brand", "rating", "label", "compound", "review_text"]
    st.dataframe(
        df[columns],
        hide_index=True,
        width="stretch",
        column_config={
            "compound": st.column_config.NumberColumn("score", format="%.3f"),
            "review_text": st.column_config.TextColumn("review", width="large"),
        },
    )


# ---------- Charts: summary tables ----------
# Each chart gets its numbers from a small function, so the math is easy to test and explain.

def sentiment_share(df):
    """% of Positive / Neutral / Negative reviews per brand (long format for Plotly)."""
    share = df.groupby("brand")["label"].value_counts(normalize=True).mul(100)
    return share.rename("percent").reset_index()


def avg_score_by_brand(df):
    """Average compound score per brand, best first."""
    return df.groupby("brand", as_index=False)["compound"].mean().sort_values("compound", ascending=False)


def avg_score_by_rating(df):
    """Average compound score for each star rating, per brand."""
    return df.groupby(["brand", "rating"], as_index=False).agg(
        compound=("compound", "mean"), reviews=("compound", "size")
    )


def monthly_sentiment(df):
    """Average compound score per brand per month (only rows that have a date)."""
    dated = df.dropna(subset=["date"]).copy()
    dated["month"] = dated["date"].dt.to_period("M").dt.to_timestamp()
    return dated.groupby(["brand", "month"], as_index=False)["compound"].mean()


def has_dates(df):
    """True only if the data has a 'date' column with at least one real date."""
    return "date" in df.columns and df["date"].notna().any()


# ---------- Charts: figures ----------

def chart_sentiment_share(df):
    """Stacked bar: what share of each brand's reviews is Positive / Neutral / Negative."""
    fig = px.bar(
        sentiment_share(df), x="percent", y="brand", color="label", orientation="h",
        category_orders={"label": LABEL_ORDER}, color_discrete_map=LABEL_COLORS,
        text_auto=".0f", labels={"percent": "% of reviews", "brand": "", "label": ""},
        title="Sentiment mix per brand",
    )
    fig.update_traces(marker_line_color="white", marker_line_width=2,  # thin gap between segments
                      hovertemplate="%{y}: %{x:.1f}%<extra></extra>")
    fig.update_layout(xaxis_range=[0, 100], legend_orientation="h", legend_y=-0.2)
    return fig


def chart_avg_score(df):
    """Bar: one average sentiment number per brand, ranked."""
    fig = px.bar(
        avg_score_by_brand(df), x="brand", y="compound", text_auto="+.3f",
        labels={"compound": "Avg compound score", "brand": ""},
        title="Average sentiment score per brand",
    )
    fig.update_traces(marker_color=LABEL_COLORS["Positive"], hovertemplate="%{x}: %{y:+.3f}<extra></extra>")
    return fig


def chart_rating_vs_score(df, brand_colors):
    """Lines: average text sentiment at each star rating.

    Normally the line rises from 1 to 5 stars. Where it doesn't, the stars and the
    text disagree (e.g. sarcasm, typos, or polite complaints).
    """
    fig = px.line(
        avg_score_by_rating(df), x="rating", y="compound", color="brand", markers=True,
        color_discrete_map=brand_colors, custom_data=["reviews"],
        labels={"rating": "Star rating", "compound": "Avg compound score", "brand": ""},
        title="Star rating vs. text sentiment",
    )
    fig.update_traces(line_width=2, marker_size=8,
                      hovertemplate="%{y:+.3f} at %{x}★ (%{customdata[0]} reviews)<extra></extra>")
    fig.add_hline(y=0, line_dash="dot", line_color="gray")  # above 0 = positive text
    fig.update_layout(xaxis_dtick=1, hovermode="x unified")
    return fig


def chart_over_time(df, brand_colors):
    """Lines: average sentiment per month for each brand."""
    fig = px.line(
        monthly_sentiment(df), x="month", y="compound", color="brand", markers=True,
        color_discrete_map=brand_colors,
        labels={"month": "", "compound": "Avg compound score", "brand": ""},
        title="Average sentiment over time (monthly)",
    )
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_layout(hovermode="x unified")
    return fig


def show_charts(df, brand_colors):
    """Competitor benchmarking section."""
    st.subheader("Competitor benchmarking")
    left, right = st.columns(2)
    left.plotly_chart(chart_sentiment_share(df), width="stretch")
    right.plotly_chart(chart_avg_score(df), width="stretch")
    st.plotly_chart(chart_rating_vs_score(df, brand_colors), width="stretch")

    # The Kaggle phone dataset has no dates, so we skip this chart instead of crashing
    if has_dates(df):
        st.plotly_chart(chart_over_time(df, brand_colors), width="stretch")
    else:
        st.caption("No review dates in this dataset, so the over-time chart is hidden.")


# ---------- Top complaints ----------

def show_pain_points(df, brands):
    """Summarize one brand's complaints, clearly saying which mode produced the result."""
    st.subheader("Top customer complaints")
    brand = st.selectbox("Brand", brands, key="pain_brand")

    # Results are kept in session_state, so clicking other widgets doesn't
    # re-run the summary (and doesn't pay for another API call)
    results = st.session_state.setdefault("pain_points", {})
    if st.button("Summarize complaints", type="primary"):
        with st.spinner(f"Analysing {brand}'s negative reviews..."):
            results[brand] = summarize_pain_points(df, brand)

    result = results.get(brand)
    if result is None:
        st.caption("Click the button to summarize this brand's negative reviews.")
        return

    if result["mode"] == AI_MODE:
        st.success(f"**{AI_MODE}**, based on {result['review_count']} negative reviews")
    else:
        st.info(f"**Offline keyword analysis**, based on {result['review_count']} negative reviews")
        if result["reason"]:
            st.caption(result["reason"])

    if result["points"]:
        st.markdown("\n".join(f"- {point}" for point in result["points"]))
    else:
        st.write("Not enough data to find pain points.")


# ---------- Real-time processing ----------

def show_single_review_scorer():
    """Type any review and see its score and label right away."""
    st.subheader("Score a single review")
    text = st.text_area(
        "Type or paste a review",
        placeholder="e.g. Terrible battery, it barely lasts half a day.",
        help="Press Ctrl+Enter (Cmd+Enter on Mac) or click outside the box to score it.",
    )
    if not text.strip():
        return
    score = score_text(text)
    col1, col2 = st.columns(2)
    col1.metric("Compound score", f"{score:+.3f}", help="-1 = very negative, +1 = very positive")
    col2.metric("Label", label_score(score))


def validate_upload(df):
    """Return an error message if the uploaded table can't be scored, otherwise None."""
    missing = [col for col in REQUIRED_UPLOAD_COLUMNS if col not in df.columns]
    if missing:
        found = ", ".join(df.columns) or "no columns"
        return f"Missing required column(s): {', '.join(missing)}. Found: {found}."
    if df.empty:
        return "The file has headers but no rows."
    if len(df) > MAX_UPLOAD_ROWS:
        return f"The file has {len(df):,} rows; the limit is {MAX_UPLOAD_ROWS:,}."
    return None


def read_upload(uploaded_file):
    """Read an uploaded CSV, tidying column names so 'Review_Text ' still matches."""
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip().str.lower()
    return df


def show_csv_scorer():
    """Upload a new CSV of reviews and score every row on the spot."""
    st.subheader("Score a CSV file")
    st.caption("Needs a `review_text` column. `brand` and `rating` columns are optional.")
    uploaded = st.file_uploader("Upload a CSV", type="csv")
    if uploaded is None:
        return

    try:
        df = read_upload(uploaded)
    except Exception:  # empty file, wrong encoding, not really a CSV, ...
        st.error("Couldn't read that file. Please upload a valid CSV (comma-separated, UTF-8).")
        return

    error = validate_upload(df)
    if error:
        st.error(error)
        return

    scored = add_sentiment(df)
    st.success(f"Scored {len(scored):,} reviews.")
    counts = scored["label"].value_counts(normalize=True).mul(100)
    col1, col2, col3 = st.columns(3)
    for col, label in zip((col1, col2, col3), LABEL_ORDER):
        col.metric(f"% {label}", f"{counts.get(label, 0):.1f}%")

    st.dataframe(scored, hide_index=True, width="stretch")
    st.download_button("Download scored CSV", scored.to_csv(index=False), "scored_reviews.csv", "text/csv")


# ---------- Main ----------

def show_dashboard(reviews):
    """The main dashboard tab: KPIs, charts and the review table for the chosen brands."""
    selected = sidebar_brand_filter(reviews)
    if not selected:
        # Show a hint instead of empty charts / dividing by zero
        st.warning("Select at least one brand in the sidebar.")
        return

    # Colors are based on ALL brands, not just the selected ones, so they never shift
    all_brands = sorted(reviews["brand"].unique())
    brand_colors = {b: BRAND_PALETTE[i % len(BRAND_PALETTE)] for i, b in enumerate(all_brands)}

    filtered = reviews[reviews["brand"].isin(selected)]
    show_kpis(filtered)
    st.divider()
    show_charts(filtered, brand_colors)
    st.divider()
    show_pain_points(filtered, selected)
    st.divider()
    show_review_table(filtered)


def main():
    st.set_page_config(page_title="AlphaPipeline", layout="wide")
    st.title("AlphaPipeline")
    st.caption("Brand sentiment & competitor dashboard")

    data_file, using_sample = choose_data_file()
    reviews = load_and_score(str(data_file))  # str: a simple, hashable cache key

    if using_sample:
        st.info(
            "Showing **placeholder sample data** (fake brands A–D). "
            "Run `prepare_data.py` to create `data/reviews.csv` with real reviews."
        )

    dashboard_tab, live_tab = st.tabs(["Dashboard", "Live scoring"])
    with dashboard_tab:
        show_dashboard(reviews)
    with live_tab:
        show_single_review_scorer()
        st.divider()
        show_csv_scorer()


main()
