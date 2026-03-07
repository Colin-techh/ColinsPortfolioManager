#!/usr/bin/env python3
"""
Scrape Finviz's growth screener and save a structured snapshot for reuse.

What this gets:
- Stocks that match a predefined Finviz growth-oriented filter set.
- The screener columns shown by Finviz (valuation, growth, price/volume, performance, etc.).

What this data means / how to use it later:
- `rows` is the full table as returned by Finviz (string values, easy for display/audit).
- `tickers` is a deduplicated list for downstream data pulls (price/indicator pipelines).
- `summary` and `meta` provide context so other scripts can validate freshness and filters used.
"""

import datetime as dt
import json
from io import StringIO
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"

BASE_URL = "https://finviz.com/screener.ashx"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}

FILTERS = (
    "fa_epsqoq_o15,fa_epsyoy_pos,fa_epsyoy1_o25,fa_grossmargin_pos,"
    "fa_salesqoq_o25,ind_stocksonly,sh_avgvol_o300,sh_insttrans_pos,"
    "sh_price_o10,ta_perf_52w50o,ta_sma200_pa,ta_sma50_pa"
)


def build_url(start_row: int) -> str:
    params = {
        "v": "151",
        "f": FILTERS,
        "ft": "4",
        "o": "-marketcap",
        "r": str(start_row),
    }
    return f"{BASE_URL}?{urlencode(params)}"


def read_html(url: str) -> str:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def extract_screener_table(html: str) -> pd.DataFrame:
    tables = pd.read_html(StringIO(html))
    best_df = None
    best_rows = -1
    required_cols = {"No.", "Ticker", "Company", "Sector", "Industry", "Country"}

    for table in tables:
        df = table.copy()
        df.columns = [str(c) for c in df.columns]
        if not required_cols.issubset(set(df.columns)):
            continue

        numeric_no = pd.to_numeric(df["No."], errors="coerce")
        data_rows = int(numeric_no.notna().sum())
        if data_rows == 0:
            continue

        # Prefer tables with the most actual screener rows.
        if data_rows > best_rows:
            best_rows = data_rows
            best_df = df[numeric_no.notna()].copy()

    if best_df is not None:
        return best_df

    raise RuntimeError("Could not find Finviz screener table with Ticker/No. columns.")


def scrape_growth_screener(max_pages: int = 30, page_size: int = 20) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    for page in range(max_pages):
        start_row = 1 + (page * page_size)
        url = build_url(start_row)
        print(f"Fetching Finviz page {page + 1} (r={start_row})...")

        html = read_html(url)
        table = extract_screener_table(html)

        if table.empty:
            break

        table = table.drop(columns=["No."], errors="ignore")
        table = table.drop_duplicates(subset=["Ticker"], keep="first")
        frames.append(table)

        # Finviz usually returns at most page_size rows per page.
        if table.shape[0] < page_size:
            break

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Ticker"], keep="first")
    combined = combined.set_index("Ticker", drop=True)
    return combined


def write_snapshot(df: pd.DataFrame, output_path: Path = OUTPUT_JSON_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    tickers = df.index.astype(str).tolist()
    rows = []
    for ticker, row in df.iterrows():
        record: Dict[str, str] = {"ticker": str(ticker)}
        for col, val in row.items():
            record[str(col)] = None if pd.isna(val) else str(val)
        rows.append(record)

    payload = {
        "meta": {
            "generated_at_utc": now_utc,
            "source": "finviz",
            "screener_url_base": BASE_URL,
            "filters": FILTERS.split(","),
            "sort": "-marketcap",
            "view_code": "151",
        },
        "summary": {
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
            "columns": [str(c) for c in df.columns],
        },
        "tickers": tickers,
        "rows": rows,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    df = scrape_growth_screener()
    if df.empty:
        raise RuntimeError("No rows returned from Finviz growth screener.")

    print("\nGrowth Stocks Screener (first 25 rows):")
    print(df.head(25).to_string())

    write_snapshot(df, OUTPUT_JSON_PATH)
    print(f"\nSaved Finviz growth snapshot to: {OUTPUT_JSON_PATH}")
    print(f"Ticker count: {df.shape[0]}")


if __name__ == "__main__":
    main()
