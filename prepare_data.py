"""Turn the raw Kaggle file into a small, clean data/reviews.csv.

Usage:
    python prepare_data.py --list                  # just show the top 10 brands
    python prepare_data.py                         # use the 4 brands with the most reviews
    python prepare_data.py --brands "Samsung,Apple,LG,BLU"   # choose brands yourself
"""

import argparse
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RAW_FILE = DATA_DIR / "raw" / "Amazon_Unlocked_Mobile.csv"
OUT_FILE = DATA_DIR / "reviews.csv"

REVIEWS_PER_BRAND = 120
MIN_WORDS = 5
RANDOM_STATE = 42  # fixed seed -> the same "random" sample every run


def load_raw(path):
    """Read only the columns we need and rename them to our standard names."""
    df = pd.read_csv(path, usecols=["Brand Name", "Reviews", "Rating"])
    df = df.rename(columns={"Brand Name": "brand", "Reviews": "review_text", "Rating": "rating"})
    # This dataset has no review dates, so we add an empty column (the app skips the time chart)
    df["date"] = pd.NA
    return df


def standardize_brands(df):
    """Merge spellings like 'samsung' / 'Samsung ' into one name.

    We group by the lowercase version and keep the most common original spelling,
    so 'LG' stays 'LG' (title-casing would wrongly turn it into 'Lg').
    """
    df["brand"] = df["brand"].str.strip()
    key = df["brand"].str.lower()
    best_name = df.groupby(key)["brand"].agg(lambda names: names.value_counts().idxmax())
    df["brand"] = key.map(best_name)
    return df


def clean(df):
    """Remove rows that would add noise to the sentiment analysis."""
    df = df.dropna(subset=["brand", "review_text"])
    # Collapse extra spaces/newlines inside the text and trim the ends
    df["review_text"] = df["review_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["review_text"] != ""]
    df = df.drop_duplicates(subset="review_text")
    # Very short reviews ("Good", "ok phone") carry little information
    df = df[df["review_text"].str.split().str.len() >= MIN_WORDS]
    df = standardize_brands(df)
    return df


def top_brands(df, n=10):
    """Number of clean reviews per brand, biggest first."""
    return df["brand"].value_counts().head(n)


def sample_brands(df, brands):
    """Take the same number of random reviews from each brand, so comparisons are fair."""
    parts = []
    for brand in brands:
        brand_rows = df[df["brand"] == brand]
        if len(brand_rows) < REVIEWS_PER_BRAND:
            raise ValueError(f"'{brand}' has only {len(brand_rows)} clean reviews (need {REVIEWS_PER_BRAND}).")
        parts.append(brand_rows.sample(n=REVIEWS_PER_BRAND, random_state=RANDOM_STATE))
    return pd.concat(parts, ignore_index=True)


def print_summary(df):
    print(f"\nSaved {len(df)} reviews to {OUT_FILE}")
    print("\nRows per brand:")
    print(df["brand"].value_counts().to_string())
    print("\nRating spread (count of each star rating per brand):")
    print(pd.crosstab(df["brand"], df["rating"]).to_string())


def main():
    parser = argparse.ArgumentParser(description="Prepare data/reviews.csv from the raw Kaggle file.")
    parser.add_argument("--list", action="store_true", help="only show the top 10 brands")
    parser.add_argument("--brands", help='comma-separated brand names, e.g. "Samsung,Apple,LG,BLU"')
    args = parser.parse_args()

    if not RAW_FILE.exists():
        raise SystemExit(f"Raw file not found: {RAW_FILE}\nDownload it from Kaggle first (see README).")

    print("Loading and cleaning the raw file (this takes a few seconds)...")
    df = clean(load_raw(RAW_FILE))
    print(f"{len(df):,} clean reviews remain.\n")

    print("Top 10 brands by number of clean reviews:")
    print(top_brands(df).to_string())
    if args.list:
        return

    if args.brands:
        brands = [b.strip() for b in args.brands.split(",")]
    else:
        brands = list(top_brands(df, n=4).index)
    print(f"\nUsing brands: {brands}")

    sample = sample_brands(df, brands)
    sample[["brand", "review_text", "rating", "date"]].to_csv(OUT_FILE, index=False)
    print_summary(sample)


if __name__ == "__main__":
    main()
