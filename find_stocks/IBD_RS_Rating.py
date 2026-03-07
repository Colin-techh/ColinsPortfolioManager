#!/usr/bin/env python3
"""
Compute IBD-style Relative Strength (RS) ratings for S&P 500 tickers.

What this script gets:
- Daily price history for S&P 500 stocks and the S&P 500 index (^GSPC) from yfinance.
- A weighted momentum-style return per stock (recent quarter weighted more heavily).

What the output data means:
- `relative_strength`: stock weighted return divided by benchmark weighted return.
- `rs_rating`: percentile rank (0-100) of relative strength vs other S&P 500 stocks.
- `rs_ranked`: full ranked list; `leaders` contains quick top-10 views.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

try:
    import yfinance as yf
except ModuleNotFoundError:
    raise SystemExit("Missing dependency: yfinance. Install with: python -m pip install yfinance")


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
TICKER_CACHE_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "sp500_ibd_rs_rating.json"
SP500_INDEX = "^GSPC"

LOOKBACK_DAYS = 365
BATCH_SIZE = 100
LONG_WINDOW_DAYS = 252
RECENT_WINDOW_DAYS = 63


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
        raise RuntimeError(f"No tickers found in {cache_path}")
    return tickers


def _extract_adj_close(df: pd.DataFrame, requested: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        level0 = set(df.columns.get_level_values(0))
        level1 = set(df.columns.get_level_values(1))
        if "Adj Close" in level0:
            return df["Adj Close"]
        if "Adj Close" in level1:
            return df.xs("Adj Close", axis=1, level=1, drop_level=True)
        if "Close" in level0:
            return df["Close"]
        if "Close" in level1:
            return df.xs("Close", axis=1, level=1, drop_level=True)
        raise RuntimeError("No Adj Close/Close columns found in yfinance response.")

    if "Adj Close" in df.columns and len(requested) == 1:
        return pd.DataFrame({requested[0]: df["Adj Close"]})
    if "Close" in df.columns and len(requested) == 1:
        return pd.DataFrame({requested[0]: df["Close"]})

    raise RuntimeError("Unexpected data shape while extracting prices.")


def download_prices(tickers: List[str], start_date: dt.date, end_date: dt.date) -> pd.DataFrame:
    frames = []
    total = len(tickers)

    for i in range(0, total, BATCH_SIZE):
        chunk = tickers[i : i + BATCH_SIZE]
        label = f"{i + 1}-{min(i + BATCH_SIZE, total)}"
        print(f"Downloading prices {label} of {total}...")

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
        close = _extract_adj_close(raw, chunk)
        if not close.empty:
            frames.append(close)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined


def calc_weighted_return(close: pd.Series) -> float:
    # Weighted return where recent quarter has 2x weight vs long window.
    recent = close.tail(RECENT_WINDOW_DAYS)
    long = close.tail(LONG_WINDOW_DAYS)

    if recent.shape[0] < RECENT_WINDOW_DAYS or long.shape[0] < LONG_WINDOW_DAYS:
        raise ValueError("insufficient_history")

    recent_return = (recent.iloc[-1] / recent.iloc[0]) - 1.0
    long_return = (long.iloc[-1] / long.iloc[0]) - 1.0
    return ((2.0 * recent_return) + long_return) / 3.0


def compute_rs_table(stock_close: pd.DataFrame, index_close: pd.Series) -> Tuple[pd.DataFrame, Dict[str, str]]:
    benchmark_return = calc_weighted_return(index_close.dropna())
    if benchmark_return == 0:
        raise RuntimeError("S&P 500 benchmark return is zero; cannot compute relative strength.")

    rows = []
    skipped: Dict[str, str] = {}

    for ticker in stock_close.columns:
        series = stock_close[ticker].dropna()
        if series.empty:
            skipped[ticker] = "no_data"
            continue

        try:
            weighted_return = calc_weighted_return(series)
            relative_strength = weighted_return / benchmark_return
            rows.append(
                {
                    "Ticker": ticker,
                    "WeightedReturn": float(weighted_return),
                    "RelativeStrength": float(relative_strength),
                    "LatestClose": float(series.iloc[-1]),
                }
            )
        except ValueError as exc:
            skipped[ticker] = str(exc)

    if not rows:
        raise RuntimeError("No valid ticker rows were computed.")

    df = pd.DataFrame(rows).sort_values("RelativeStrength", ascending=False).reset_index(drop=True)
    df["RS_Rating"] = df["RelativeStrength"].rank(pct=True, method="max") * 100.0
    df["RS_Rating"] = df["RS_Rating"].round(2)
    return df, skipped


def write_output_json(
    output_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    rs_df: pd.DataFrame,
    skipped: Dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "ticker": str(row["Ticker"]),
            "rs_rating": float(row["RS_Rating"]),
            "relative_strength": float(row["RelativeStrength"]),
            "weighted_return": float(row["WeightedReturn"]),
            "close": float(row["LatestClose"]),
        }
        for _, row in rs_df.iterrows()
    ]

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "date_range": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "benchmark": SP500_INDEX,
            "method": {
                "name": "IBD-style Relative Strength",
                "long_window_days": LONG_WINDOW_DAYS,
                "recent_window_days": RECENT_WINDOW_DAYS,
                "recent_weight": 2.0,
                "long_weight": 1.0,
            },
            "source": "yfinance",
        },
        "summary": {
            "ticker_count_computed": int(rs_df.shape[0]),
            "ticker_count_skipped": int(len(skipped)),
        },
        "leaders": {
            "top_10_by_rs_rating": records[:10],
            "top_10_by_relative_strength": sorted(records, key=lambda r: r["relative_strength"], reverse=True)[:10],
        },
        "rs_ranked": records,
        "skipped_tickers": skipped,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=LOOKBACK_DAYS)

    tickers = load_sp500_tickers()
    print(f"Loaded {len(tickers)} S&P 500 tickers from {TICKER_CACHE_PATH}")

    stock_prices = download_prices(tickers, start_date, end_date)
    if stock_prices.empty:
        raise RuntimeError("No stock price data returned from yfinance.")

    index_prices_df = download_prices([SP500_INDEX], start_date, end_date)
    if index_prices_df.empty or SP500_INDEX not in index_prices_df.columns:
        raise RuntimeError("No benchmark data returned for ^GSPC.")

    rs_df, skipped = compute_rs_table(stock_prices, index_prices_df[SP500_INDEX])
    print("\nTop 20 RS ratings:")
    print(
        rs_df.head(20).to_string(
            index=False,
            formatters={
                "RS_Rating": "{:.2f}".format,
                "RelativeStrength": "{:.4f}".format,
                "WeightedReturn": "{:.4f}".format,
                "LatestClose": "{:.2f}".format,
            },
        )
    )

    write_output_json(OUTPUT_JSON_PATH, start_date, end_date, rs_df, skipped)
    print(f"\nSaved RS ratings JSON to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
