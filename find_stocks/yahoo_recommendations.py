#!/usr/bin/env python3
"""
Fetch Yahoo analyst recommendation metrics for a stock universe.

What this gets:
- Per-ticker analyst recommendation fields from Yahoo quoteSummary financialData.
- Recommendation mean (1=strong buy ... 5=sell), recommendation key, and analyst count.

What this data means / how to use it later:
- `rows` provides a reusable per-ticker snapshot for screening/ranking pipelines.
- `summary` gives coverage stats and rating bucket counts.
- `history_csv` appends daily recommendation means so you can track trend changes over time.
"""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
SP500_TICKERS_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"
FINVIZ_GROWTH_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"

OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "yahoo_recommendations_snapshot.json"
OUTPUT_CSV_PATH = DATA_OUTPUT_DIR / "yahoo_recommendations_snapshot.csv"
HISTORY_CSV_PATH = DATA_OUTPUT_DIR / "yahoo_recommendation_history.csv"

YAHOO_URL_TEMPLATE = (
    "https://query2.finance.yahoo.com/v10/finance/quoteSummary/"
    "{ticker}?modules=financialData"
)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT = 20
MAX_WORKERS = 8
MAX_TICKERS = 300


def safe_float(v: object) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def select_tickers() -> List[str]:
    # Prefer local growth snapshot for tighter, faster universe.
    if FINVIZ_GROWTH_PATH.exists():
        with FINVIZ_GROWTH_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tickers = [str(t).strip().upper() for t in payload.get("tickers", [])]
        tickers = [t for t in tickers if t]
        if tickers:
            return tickers[:MAX_TICKERS]

    if SP500_TICKERS_PATH.exists():
        with SP500_TICKERS_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tickers = [str(t).strip().upper().replace(".", "-") for t in payload]
        tickers = [t for t in tickers if t]
        if tickers:
            return tickers[:MAX_TICKERS]

    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "UNH"]


def parse_recommendation_payload(payload: Dict[str, object]) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    try:
        quote_summary = payload.get("quoteSummary", {})
        result = quote_summary.get("result", [])
        if not result:
            return None, "empty_result"
        financial_data = result[0].get("financialData", {})
        if not financial_data:
            return None, "missing_financial_data"

        rec_obj = financial_data.get("recommendationMean", {})
        analysts_obj = financial_data.get("numberOfAnalystOpinions", {})
        recommendation_key = financial_data.get("recommendationKey")
        target_obj = financial_data.get("targetMeanPrice", {})

        recommendation_mean = safe_float(rec_obj.get("raw"))
        analysts_count = int(analysts_obj.get("raw")) if analysts_obj.get("raw") is not None else None
        target_mean = safe_float(target_obj.get("raw"))
        if recommendation_mean is None and recommendation_key is None and analysts_count is None:
            return None, "missing_recommendation_fields"

        return {
            "recommendation_mean": recommendation_mean,
            "recommendation_key": str(recommendation_key).lower() if recommendation_key else None,
            "analyst_count": analysts_count,
            "target_mean_price": target_mean,
        }, None
    except Exception as exc:
        return None, f"parse_error:{type(exc).__name__}"


def fetch_one(ticker: str, session: requests.Session) -> Tuple[str, Optional[Dict[str, object]], Optional[str]]:
    url = YAHOO_URL_TEMPLATE.format(ticker=ticker)
    for _ in range(3):
        try:
            resp = session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            if resp.status_code in {429, 500, 502, 503, 504}:
                continue
            resp.raise_for_status()
            parsed, err = parse_recommendation_payload(resp.json())
            return ticker, parsed, err
        except Exception as exc:
            last_err = f"{type(exc).__name__}"
    # Fallback path: yfinance info scraper (also Yahoo-backed, different transport).
    try:
        info = yf.Ticker(ticker).info
        rec = safe_float(info.get("recommendationMean"))
        key = info.get("recommendationKey")
        analysts = info.get("numberOfAnalystOpinions")
        target = safe_float(info.get("targetMeanPrice"))
        if rec is None and key is None and analysts is None:
            return ticker, None, f"request_failed:{last_err}"
        return (
            ticker,
            {
                "recommendation_mean": rec,
                "recommendation_key": str(key).lower() if key else None,
                "analyst_count": int(analysts) if analysts is not None else None,
                "target_mean_price": target,
            },
            None,
        )
    except Exception as exc:
        return ticker, None, f"request_failed:{last_err};yfinance_fallback_failed:{type(exc).__name__}"


def recommendation_bucket(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    if value <= 1.5:
        return "strong_buy"
    if value <= 2.5:
        return "buy"
    if value <= 3.5:
        return "hold"
    if value <= 4.5:
        return "underperform"
    return "sell"


def update_history_csv(path: Path, rows: List[Dict[str, object]], date_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = [r["ticker"] for r in rows]
    vals = [r["recommendation_mean"] for r in rows]
    current = pd.DataFrame({"ticker": idx, date_label: vals}).set_index("ticker")

    if path.exists():
        hist = pd.read_csv(path, index_col="ticker")
        if date_label in hist.columns:
            hist = hist.drop(columns=[date_label])
        merged = hist.join(current, how="outer")
    else:
        merged = current

    merged.to_csv(path)


def write_outputs(
    output_json_path: Path,
    output_csv_path: Path,
    rows: List[Dict[str, object]],
    requested: List[str],
    skipped: Dict[str, str],
) -> None:
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["recommendation_mean", "analyst_count"], ascending=[True, False], na_position="last")
    df.to_csv(output_csv_path, index=False)

    bucket_counts: Dict[str, int] = {}
    if not df.empty and "bucket" in df.columns:
        bucket_counts = {str(k): int(v) for k, v in df["bucket"].fillna("unknown").value_counts().to_dict().items()}

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "source": "yahoo_quoteSummary_financialData",
            "scale": "1=strong_buy, 5=sell",
        },
        "summary": {
            "requested_ticker_count": int(len(requested)),
            "fetched_ticker_count": int(len(rows)),
            "skipped_count": int(len(skipped)),
            "bucket_counts": bucket_counts,
        },
        "rows": rows,
        "skipped_tickers": skipped,
    }

    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    tickers = select_tickers()
    print(f"Fetching Yahoo recommendations for {len(tickers)} tickers...")

    rows: List[Dict[str, object]] = []
    skipped: Dict[str, str] = {}

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(fetch_one, t, session) for t in tickers]
            for fut in as_completed(futures):
                ticker, rec, err = fut.result()
                if err or not rec:
                    skipped[ticker] = err or "unknown_error"
                    continue
                row = {
                    "ticker": ticker,
                    "recommendation_mean": rec["recommendation_mean"],
                    "recommendation_key": rec["recommendation_key"],
                    "analyst_count": rec["analyst_count"],
                    "target_mean_price": rec["target_mean_price"],
                }
                row["bucket"] = recommendation_bucket(row["recommendation_mean"])
                rows.append(row)

    rows = sorted(
        rows,
        key=lambda r: (
            r["recommendation_mean"] if r["recommendation_mean"] is not None else 999.0,
            -(r["analyst_count"] or 0),
        ),
    )

    if rows:
        print("\nTop recommendations (lowest mean is more bullish):")
        print(pd.DataFrame(rows).head(25).to_string(index=False))
    else:
        print("\nNo recommendation rows returned.")

    write_outputs(OUTPUT_JSON_PATH, OUTPUT_CSV_PATH, rows, tickers, skipped)
    update_history_csv(HISTORY_CSV_PATH, rows, dt.date.today().isoformat())

    print(f"\nSaved Yahoo recommendations JSON to: {OUTPUT_JSON_PATH}")
    print(f"Saved Yahoo recommendations CSV to: {OUTPUT_CSV_PATH}")
    print(f"Updated recommendation history CSV: {HISTORY_CSV_PATH}")


if __name__ == "__main__":
    main()
