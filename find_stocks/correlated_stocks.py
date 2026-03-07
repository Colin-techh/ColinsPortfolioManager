#!/usr/bin/env python3
"""
Build a stock-return correlation snapshot for S&P 500 names.

What this gets:
- Daily adjusted-close history from yfinance for the S&P 500 ticker universe.
- Daily log returns and the pairwise correlation matrix of those returns.

What this data means / how to use it later:
- `top_positive_pairs` and `top_negative_pairs` identify strongest relationships between stocks.
- `per_ticker_top_correlated` gives nearest neighbors for each ticker (for clustering, hedging, pairs ideas).
- `matrix_preview` is a compact sample of the full matrix for quick inspection.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ModuleNotFoundError:
    raise SystemExit("Missing dependency: yfinance. Install with: python -m pip install yfinance")


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
TICKER_CACHE_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "correlated_stocks_snapshot.json"

LOOKBACK_DAYS = 365
BATCH_SIZE = 100
TOP_PAIR_COUNT = 50
TOP_PER_TICKER = 10
MIN_OBSERVATIONS = 120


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
    raise RuntimeError("Unexpected yfinance data shape while extracting prices.")


def download_adjusted_closes(tickers: List[str], start_date: dt.date, end_date: dt.date) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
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
    return combined.sort_index()


def calc_log_returns(closes: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(closes / closes.shift(1))
    # Keep only tickers with enough data points for stable correlations.
    valid = returns.count() >= MIN_OBSERVATIONS
    returns = returns.loc[:, valid]
    return returns.dropna(axis=1, how="all")


def build_pair_records(corr_matrix: pd.DataFrame, top_n: int) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    if corr_matrix.empty:
        return [], []

    mask = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    upper = corr_matrix.where(mask).copy()
    upper.index.name = "ticker_1"
    upper.columns.name = "ticker_2"
    pairs = upper.stack().rename("correlation").reset_index()
    pairs["correlation"] = pairs["correlation"].astype(float)

    top_pos = pairs.sort_values("correlation", ascending=False).head(top_n)
    top_neg = pairs.sort_values("correlation", ascending=True).head(top_n)

    def _to_records(df: pd.DataFrame) -> List[Dict[str, float]]:
        return [
            {
                "ticker_1": str(row["ticker_1"]),
                "ticker_2": str(row["ticker_2"]),
                "correlation": float(row["correlation"]),
            }
            for _, row in df.iterrows()
        ]

    return _to_records(top_pos), _to_records(top_neg)


def build_per_ticker_neighbors(corr_matrix: pd.DataFrame, top_k: int) -> Dict[str, List[Dict[str, float]]]:
    neighbors: Dict[str, List[Dict[str, float]]] = {}
    for ticker in corr_matrix.columns:
        series = corr_matrix[ticker].drop(index=ticker, errors="ignore").dropna()
        ranked = series.sort_values(ascending=False).head(top_k)
        neighbors[ticker] = [
            {"ticker": str(peer), "correlation": float(value)}
            for peer, value in ranked.items()
        ]
    return neighbors


def write_snapshot(
    output_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    corr_matrix: pd.DataFrame,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_pos, top_neg = build_pair_records(corr_matrix, TOP_PAIR_COUNT)
    neighbors = build_per_ticker_neighbors(corr_matrix, TOP_PER_TICKER)

    matrix_preview_size = min(25, corr_matrix.shape[0])
    preview_tickers = corr_matrix.columns[:matrix_preview_size].tolist()
    matrix_preview = {
        str(t): {
            str(c): float(corr_matrix.loc[t, c]) if pd.notna(corr_matrix.loc[t, c]) else None
            for c in preview_tickers
        }
        for t in preview_tickers
    }

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "date_range": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "source": "yfinance",
            "return_type": "log_returns",
            "min_observations_per_ticker": MIN_OBSERVATIONS,
        },
        "summary": {
            "input_ticker_count": int(closes.shape[1]),
            "usable_ticker_count": int(returns.shape[1]),
            "trading_days": int(returns.shape[0]),
        },
        "top_positive_pairs": top_pos,
        "top_negative_pairs": top_neg,
        "per_ticker_top_correlated": neighbors,
        "matrix_preview": matrix_preview,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=LOOKBACK_DAYS)

    tickers = load_sp500_tickers()
    print(f"Loaded {len(tickers)} tickers from {TICKER_CACHE_PATH}")

    closes = download_adjusted_closes(tickers, start_date, end_date)
    if closes.empty:
        raise RuntimeError("No price data returned from yfinance.")

    returns = calc_log_returns(closes)
    if returns.empty:
        raise RuntimeError("No valid return series after filtering.")

    corr_matrix = returns.corr()
    if corr_matrix.empty:
        raise RuntimeError("Correlation matrix is empty.")

    top_pos, top_neg = build_pair_records(corr_matrix, 10)
    print("\nTop positive correlations:")
    print(pd.DataFrame(top_pos).to_string(index=False))
    print("\nTop negative correlations:")
    print(pd.DataFrame(top_neg).to_string(index=False))

    write_snapshot(OUTPUT_JSON_PATH, start_date, end_date, closes, returns, corr_matrix)
    print(f"\nSaved correlated stocks snapshot to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
