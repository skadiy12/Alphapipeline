# AlphaPipeline: AI-Powered Brand Sentiment & Competitor Dashboard

A Streamlit web app that compares how customers feel about 4 competing phone brands.
It labels every review **Positive / Neutral / Negative** with VADER, benchmarks the brands
with interactive charts, and summarizes each brand's top customer complaints with an LLM.
An offline fallback means every feature works **with or without an API key**.

<!-- Screenshot placeholder: run the app, take a screenshot, save it as docs/screenshot.png -->
![Dashboard screenshot](docs/screenshot.png)

## Features

- **KPI row**: total reviews, % positive, % negative, average sentiment score
- **Brand filter** in the sidebar
- **Competitor benchmarking charts** (Plotly)
  - Sentiment mix per brand (stacked bar)
  - Average sentiment score per brand (bar)
  - Star rating vs. text sentiment (spots reviews where stars and words disagree)
  - Sentiment over time (shown only when the data has dates)
- **Live scoring**: type any review and get its score instantly, or upload a CSV and score every row
- **Top customer complaints** for any brand:
  - **AI summary**: Claude (Haiku) lists the top 5 pain points from the brand's negative reviews
  - **Offline keyword analysis**: the most common meaningful words and phrases, used automatically
    when there's no API key or the API call fails. The app always shows which mode was used.

## Tech stack

Python · Streamlit · Pandas · Plotly · VADER (vaderSentiment) · Anthropic API (optional) · pytest

## Project structure

```
alphapipeline/
├── app.py               # Streamlit dashboard
├── sentiment.py         # VADER scoring + Positive/Neutral/Negative labels
├── summarizer.py        # LLM pain-point summary + offline keyword fallback
├── prepare_data.py      # turns the raw Kaggle file into data/reviews.csv
├── data/
│   ├── reviews.csv          # final clean dataset (480 reviews, committed)
│   ├── sample_reviews.csv   # obviously fake placeholder data (Brand A–D)
│   └── raw/                 # raw Kaggle download (NOT committed, see .gitignore)
├── tests/
│   ├── test_sentiment.py
│   └── test_summarizer.py
├── requirements.txt
└── pytest.ini
```

## How sentiment is labeled

VADER gives each review a **compound score** from -1 (very negative) to +1 (very positive):

| Compound score | Label |
|---|---|
| ≥ 0.05 | Positive |
| ≤ -0.05 | Negative |
| in between | Neutral |

VADER is rule-based: it needs no training data, runs offline and scores 480 reviews in about 0.1 s.
Known limitation: it only knows words in its dictionary and reads them without context, so typos
("Note a good phone") and polite complaints can be mislabeled. The star-rating chart helps spot these.

## Run it locally

```bash
git clone <your-repo-url>
cd alphapipeline
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It uses `data/reviews.csv` if it exists, otherwise the
fake sample data (with a notice on screen).

Run the tests:

```bash
pytest
```

## Add an Anthropic API key (optional)

Without a key, the complaints section uses offline keyword analysis. To get AI summaries:

1. Create a key at https://console.anthropic.com
2. Choose **one** way to provide it:
   - **Streamlit secrets**: create `.streamlit/secrets.toml` containing
     ```toml
     ANTHROPIC_API_KEY = "sk-ant-..."
     ```
   - **Environment variable**: `export ANTHROPIC_API_KEY="sk-ant-..."` before `streamlit run app.py`
3. Restart the app. The complaints section will show **"AI summary"**.

The key is never hard-coded. `.streamlit/secrets.toml` and `.env` are in `.gitignore`, so the key
can't be committed by accident.

**Cost controls:** small model (`claude-haiku-5-5`), at most 100 reviews per request, 400 max output
tokens, 20 s timeout. One summary costs roughly $0.0004.

## Data source

Reviews come from the Kaggle dataset
[**Amazon Reviews: Unlocked Mobile Phones**](https://www.kaggle.com/datasets/PromptCloudHQ/amazon-reviews-unlocked-mobile-phones)
by PromptCloud (413,840 Amazon reviews of unlocked phones). Credit to PromptCloud for collecting
and publishing the data.

**How the 480 reviews were selected** (`prepare_data.py`):

1. Kept only the brand, review text and star rating columns
2. Cleaned the data: dropped empty reviews, duplicate reviews (the same review is often listed
   once per color or storage variant) and reviews shorter than 5 words; collapsed extra whitespace;
   merged brand spellings (e.g. "samsung" and "Samsung")
3. 128,985 clean reviews remained. The 4 brands with the most reviews were chosen:
   **Samsung, BLU, Apple, LG**
4. Randomly sampled **120 reviews per brand** (`random_state=42`, so the sample is reproducible)
   for **480 reviews** in total. Equal counts keep the brand comparison fair.

The dataset has no review dates, so the over-time chart is hidden for this data.

To rebuild `data/reviews.csv`, download `Amazon_Unlocked_Mobile.csv` from Kaggle into `data/raw/`, then:

```bash
python prepare_data.py --list                              # see the top 10 brands
python prepare_data.py --brands "Samsung,BLU,Apple,LG"     # build the dataset
```

## Deploy on Streamlit Community Cloud (free)

1. Push this project to a **public GitHub repository** (the `.gitignore` keeps out the raw data,
   the virtual environment and secrets).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Pick your repository and branch, and set **Main file path** to `app.py`.
5. *(Optional, for AI summaries)* Open **Advanced settings** → **Secrets** and paste:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
6. Click **Deploy**. You'll get a public URL like `https://<your-app-name>.streamlit.app`.

Without the secret, the deployed app still works and uses offline keyword analysis.
