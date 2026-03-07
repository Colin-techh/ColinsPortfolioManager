#!/usr/bin/env python3
"""
Fetch recent Finviz headlines and compute per-ticker news sentiment scores.

What this gets:
- Latest headlines from the Finviz news table for a configurable ticker set.
- A sentiment score per headline plus aggregate sentiment per ticker.

What this data means / how to use it later:
- `headlines` stores recent news items with timestamps and sentiment values.
- `ticker_summary` provides mean/median sentiment and positive/negative headline mix.
- `ranked_tickers` helps prioritize symbols for deeper review in later analysis scripts.
"""

import datetime as dt
import json
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

try:
    import nltk
except ModuleNotFoundError:
    raise SystemExit("Missing dependency: nltk. Install with: python -m pip install nltk")


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "stock_news_sentiment_snapshot.json"
FINVIZ_GROWTH_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"

FINVIZ_QUOTE_URL = "https://finviz.com/quote.ashx?t="
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "UNH"]
MAX_TICKERS = 30
HEADLINES_PER_TICKER = 10


def ensure_vader() -> None:
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


def select_tickers() -> List[str]:
    if FINVIZ_GROWTH_PATH.exists():
        with FINVIZ_GROWTH_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tickers = [str(t).strip().upper() for t in payload.get("tickers", [])]
        tickers = [t for t in tickers if t]
        if tickers:
            return tickers[:MAX_TICKERS]
    return DEFAULT_TICKERS[:MAX_TICKERS]


def parse_news_datetime(raw: str, last_date: Optional[dt.date]) -> Tuple[Optional[dt.datetime], Optional[dt.date]]:
    text = str(raw).strip()
    if not text:
        return None, last_date

    now = dt.datetime.now()
    parts = text.split()

    # Finviz rows are either "Mar-07-26 08:12AM" or just "08:12AM".
    if len(parts) == 2:
        try:
            stamp = dt.datetime.strptime(text, "%b-%d-%y %I:%M%p")
            return stamp, stamp.date()
        except ValueError:
            return None, last_date

    if len(parts) == 1 and last_date is not None:
        try:
            tm = dt.datetime.strptime(parts[0], "%I:%M%p").time()
            return dt.datetime.combine(last_date, tm), last_date
        except ValueError:
            return None, last_date

    # Fallback for uncommon strings like "Today 09:45AM".
    if len(parts) == 2 and parts[0].lower() in {"today", "yesterday"}:
        try:
            tm = dt.datetime.strptime(parts[1], "%I:%M%p").time()
            base_date = now.date() if parts[0].lower() == "today" else (now.date() - dt.timedelta(days=1))
            return dt.datetime.combine(base_date, tm), base_date
        except ValueError:
            return None, last_date

    return None, last_date


def fetch_news_rows(ticker: str, max_rows: int = HEADLINES_PER_TICKER) -> List[Dict[str, object]]:
    url = FINVIZ_QUOTE_URL + ticker
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    tables = pd.read_html(StringIO(html), attrs={"id": "news-table"})
    if not tables:
        return []

    table = tables[0].copy()
    if table.empty or table.shape[1] < 2:
        return []

    table = table.iloc[:, :2]
    table.columns = ["datetime_raw", "headline"]
    table = table.head(max_rows)

    rows: List[Dict[str, object]] = []
    last_date: Optional[dt.date] = None
    for _, r in table.iterrows():
        ts, last_date = parse_news_datetime(str(r["datetime_raw"]), last_date)
        rows.append(
            {
                "ticker": ticker,
                "datetime_raw": str(r["datetime_raw"]).strip(),
                "published_at": ts.isoformat() if ts is not None else None,
                "headline": str(r["headline"]).strip(),
            }
        )
    return rows


def score_sentiment(rows: List[Dict[str, object]], analyzer: SentimentIntensityAnalyzer) -> List[Dict[str, object]]:
    scored: List[Dict[str, object]] = []
    for row in rows:
        headline = str(row["headline"])
        score = analyzer.polarity_scores(headline)
        out = dict(row)
        out["sentiment_compound"] = float(score["compound"])
        out["sentiment_pos"] = float(score["pos"])
        out["sentiment_neu"] = float(score["neu"])
        out["sentiment_neg"] = float(score["neg"])
        scored.append(out)
    return scored


def summarize_by_ticker(scored_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not scored_rows:
        return []

    df = pd.DataFrame(scored_rows)
    out: List[Dict[str, object]] = []
    for ticker, grp in df.groupby("ticker"):
        comp = pd.to_numeric(grp["sentiment_compound"], errors="coerce")
        pos_count = int((comp > 0.05).sum())
        neg_count = int((comp < -0.05).sum())
        neu_count = int(grp.shape[0] - pos_count - neg_count)
        out.append(
            {
                "ticker": str(ticker),
                "headline_count": int(grp.shape[0]),
                "mean_sentiment": float(comp.mean()),
                "median_sentiment": float(comp.median()),
                "positive_headlines": pos_count,
                "neutral_headlines": neu_count,
                "negative_headlines": neg_count,
            }
        )
    out.sort(key=lambda x: x["mean_sentiment"], reverse=True)
    return out


def write_snapshot(
    output_path: Path,
    tickers: List[str],
    scored_rows: List[Dict[str, object]],
    ticker_summary: List[Dict[str, object]],
    skipped: Dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "source": "finviz",
            "sentiment_model": "nltk_vader",
            "headlines_per_ticker": HEADLINES_PER_TICKER,
        },
        "summary": {
            "requested_ticker_count": int(len(tickers)),
            "scored_headline_count": int(len(scored_rows)),
            "ticker_summary_count": int(len(ticker_summary)),
            "skipped_count": int(len(skipped)),
        },
        "ranked_tickers": ticker_summary,
        "headlines": scored_rows,
        "skipped_tickers": skipped,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    ensure_vader()
    analyzer = SentimentIntensityAnalyzer()
    tickers = select_tickers()
    print(f"Analyzing news sentiment for {len(tickers)} tickers...")

    scored_rows: List[Dict[str, object]] = []
    skipped: Dict[str, str] = {}
    for i, ticker in enumerate(tickers, start=1):
        print(f"Fetching headlines {i}/{len(tickers)}: {ticker}")
        try:
            rows = fetch_news_rows(ticker, HEADLINES_PER_TICKER)
            if not rows:
                skipped[ticker] = "no_news_rows"
                continue
            scored_rows.extend(score_sentiment(rows, analyzer))
        except Exception as exc:
            skipped[ticker] = f"{type(exc).__name__}: {exc}"

    ticker_summary = summarize_by_ticker(scored_rows)
    print("\nTop sentiment tickers:")
    if ticker_summary:
        print(pd.DataFrame(ticker_summary).head(20).to_string(index=False))
    else:
        print("No sentiment rows available.")

    write_snapshot(OUTPUT_JSON_PATH, tickers, scored_rows, ticker_summary, skipped)
    print(f"\nSaved news sentiment snapshot to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
