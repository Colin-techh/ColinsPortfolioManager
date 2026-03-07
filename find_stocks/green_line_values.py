#!/usr/bin/env python3
"""
Compute Green Line Value (GLV) proximity for a stock universe.

What this gets:
- Daily OHLCV data from yfinance for S&P 500 tickers.
- A "green line value" per ticker defined here as the highest monthly high in the lookback period,
  after filtering out low-liquidity daily rows.

What this data means / how to use it later:
- `rows` contains each ticker's latest close, GLV, and percent difference vs GLV.
- `watchlist_within_5pct` is a quick list of names currently within +/-5% of GLV.
- `summary` + `meta` make this snapshot reproducible for downstream scripts.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

try:
    import yfinance as yf
except ModuleNotFoundError:
    raise SystemExit("Missing dependency: yfinance. Install with: python -m pip install yfinance")


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
TICKER_CACHE_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "green_line_values_snapshot.json"

LOOKBACK_DAYS = 365
BATCH_SIZE = 100
MIN_DAILY_VOLUME = 1000
WATCHLIST_THRESHOLD_PCT = 5.0


def load_sp500_tickers(cache_path: Path = TICKER_CACHE_PATH) -> List[str]:
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Ticker cache not found at {cache_path}. "
            "Run find_stocks/get_rsi_tickers.py first to generate it."
        )
    with cache_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    tickers = [str(t).strip().upper().replace(".", "-") for t in raw]
    tickers = [t for t in tickers if t]
    if not tickers:
        raise RuntimeError("Ticker cache is empty.")
    return tickers


def _extract_field(df: pd.DataFrame, requested: List[str], field: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        level0 = set(df.columns.get_level_values(0))
        level1 = set(df.columns.get_level_values(1))
        if field in level0:
            return df[field]
        if field in level1:
            return df.xs(field, axis=1, level=1, drop_level=True)
        return pd.DataFrame()

    if field in df.columns and len(requested) == 1:
        return pd.DataFrame({requested[0]: df[field]})
    return pd.DataFrame()


def download_ohlcv_panels(
    tickers: List[str], start_date: dt.date, end_date: dt.date
) -> Dict[str, pd.DataFrame]:
    highs = []
    closes = []
    volumes = []
    total = len(tickers)

    for i in range(0, total, BATCH_SIZE):
        chunk = tickers[i : i + BATCH_SIZE]
        label = f"{i + 1}-{min(i + BATCH_SIZE, total)}"
        print(f"Downloading OHLCV {label} of {total}...")
        raw = yf.download(
            tickers=chunk,
            start=start_date,
            end=end_date + dt.timedelta(days=1),
            interval="1d",
            auto_adjust=False,
            group_by="ticker",
            progress=False,
            threads=True,
        )

        h = _extract_field(raw, chunk, "High")
        c = _extract_field(raw, chunk, "Adj Close")
        if c.empty:
            c = _extract_field(raw, chunk, "Close")
        v = _extract_field(raw, chunk, "Volume")

        if not h.empty:
            highs.append(h)
        if not c.empty:
            closes.append(c)
        if not v.empty:
            volumes.append(v)

    if not highs or not closes or not volumes:
        return {"high": pd.DataFrame(), "close": pd.DataFrame(), "volume": pd.DataFrame()}

    high_df = pd.concat(highs, axis=1).loc[:, lambda x: ~x.columns.duplicated()].sort_index()
    close_df = pd.concat(closes, axis=1).loc[:, lambda x: ~x.columns.duplicated()].sort_index()
    volume_df = pd.concat(volumes, axis=1).loc[:, lambda x: ~x.columns.duplicated()].sort_index()
    return {"high": high_df, "close": close_df, "volume": volume_df}


def compute_glv_for_ticker(
    ticker: str, high_s: pd.Series, close_s: pd.Series, volume_s: pd.Series
) -> Optional[Dict[str, object]]:
    high = pd.to_numeric(high_s, errors="coerce")
    close = pd.to_numeric(close_s, errors="coerce")
    volume = pd.to_numeric(volume_s, errors="coerce")

    df = pd.DataFrame({"high": high, "close": close, "volume": volume}).dropna(subset=["high", "close", "volume"])
    if df.empty:
        return None

    df = df[df["volume"] >= MIN_DAILY_VOLUME]
    if df.empty:
        return None

    monthly_groups = df["high"].groupby(df.index.to_period("M"))
    monthly_high_values = monthly_groups.max().dropna()
    if monthly_high_values.empty:
        return None

    glv_period = monthly_high_values.idxmax()
    glv_value = float(monthly_high_values.loc[glv_period])
    # Use the actual daily timestamp where the month high occurred.
    glv_ts = monthly_groups.idxmax().loc[glv_period]
    glv_date = pd.Timestamp(glv_ts).date().isoformat()
    latest_close = float(df["close"].iloc[-1])

    if latest_close == 0:
        return None

    pct_diff = ((glv_value - latest_close) / latest_close) * 100.0
    return {
        "ticker": ticker,
        "latest_close": latest_close,
        "green_line_value": glv_value,
        "green_line_date": glv_date,
        "glv_percent_diff": float(pct_diff),
        "is_within_5pct": abs(pct_diff) <= WATCHLIST_THRESHOLD_PCT,
    }


def write_snapshot(
    output_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    rows: List[Dict[str, object]],
    skipped: Dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows_sorted = sorted(rows, key=lambda r: abs(float(r["glv_percent_diff"])))
    watchlist = [r for r in rows_sorted if bool(r["is_within_5pct"])]

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "date_range": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "source": "yfinance",
            "definition": {
                "green_line_value": "Highest monthly high in lookback period after min-volume filter",
                "watchlist_threshold_percent": WATCHLIST_THRESHOLD_PCT,
                "min_daily_volume": MIN_DAILY_VOLUME,
            },
        },
        "summary": {
            "row_count": int(len(rows_sorted)),
            "watchlist_count": int(len(watchlist)),
            "skipped_count": int(len(skipped)),
        },
        "watchlist_within_5pct": watchlist,
        "rows": rows_sorted,
        "skipped_tickers": skipped,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=LOOKBACK_DAYS)

    tickers = load_sp500_tickers()
    print(f"Loaded {len(tickers)} tickers from {TICKER_CACHE_PATH}")

    panels = download_ohlcv_panels(tickers, start_date, end_date)
    high_df, close_df, volume_df = panels["high"], panels["close"], panels["volume"]
    if high_df.empty or close_df.empty or volume_df.empty:
        raise RuntimeError("Failed to download required OHLCV fields from yfinance.")

    rows: List[Dict[str, object]] = []
    skipped: Dict[str, str] = {}

    usable_tickers = sorted(set(high_df.columns) & set(close_df.columns) & set(volume_df.columns))
    for ticker in usable_tickers:
        result = compute_glv_for_ticker(ticker, high_df[ticker], close_df[ticker], volume_df[ticker])
        if result is None:
            skipped[ticker] = "insufficient_valid_data"
            continue
        rows.append(result)

    if not rows:
        raise RuntimeError("No GLV rows were computed.")

    rows_sorted = sorted(rows, key=lambda r: abs(float(r["glv_percent_diff"])))
    print("\nClosest to Green Line Value (top 25):")
    print(pd.DataFrame(rows_sorted).head(25).to_string(index=False))

    write_snapshot(OUTPUT_JSON_PATH, start_date, end_date, rows, skipped)
    print(f"\nSaved GLV snapshot to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
