#!/usr/bin/env python3
"""
Run a Minervini-style trend template screener on S&P 500 stocks.

What this gets:
- Daily price history from yfinance for S&P 500 names and the S&P 500 index (^GSPC).
- Relative strength (RS) percentile ranks vs the benchmark and trend-template pass/fail checks.

What this data means / how to use it later:
- `qualified` contains stocks passing the Minervini-style conditions plus RS rank context.
- `all_evaluated` includes per-condition booleans for audit/debug and strategy refinement.
- `summary` and `meta` capture thresholds and lookback settings for reproducibility.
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
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "minervini_screener_snapshot.json"
OUTPUT_CSV_PATH = DATA_OUTPUT_DIR / "minervini_qualified.csv"

SP500_INDEX = "^GSPC"
LOOKBACK_DAYS = 500
BATCH_SIZE = 100
RS_TOP_QUANTILE = 0.70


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


def download_field(tickers: List[str], start_date: dt.date, end_date: dt.date, field: str) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    total = len(tickers)
    for i in range(0, total, BATCH_SIZE):
        chunk = tickers[i : i + BATCH_SIZE]
        label = f"{i + 1}-{min(i + BATCH_SIZE, total)}"
        print(f"Downloading {field} {label} of {total}...")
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
        panel = _extract_field(raw, chunk, field)
        if field == "Adj Close" and panel.empty:
            panel = _extract_field(raw, chunk, "Close")
        if not panel.empty:
            frames.append(panel)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.sort_index()


def weighted_return(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.shape[0] < 252:
        raise ValueError("insufficient_history")
    recent = s.tail(63)
    long = s.tail(252)
    recent_ret = (recent.iloc[-1] / recent.iloc[0]) - 1.0
    long_ret = (long.iloc[-1] / long.iloc[0]) - 1.0
    return ((2.0 * recent_ret) + long_ret) / 3.0


def compute_rs_ratings(close_df: pd.DataFrame, index_close: pd.Series) -> Tuple[pd.DataFrame, Dict[str, str]]:
    benchmark = weighted_return(index_close)
    if benchmark == 0:
        raise RuntimeError("Benchmark return is zero; cannot compute RS.")

    rows = []
    skipped: Dict[str, str] = {}
    for ticker in close_df.columns:
        s = pd.to_numeric(close_df[ticker], errors="coerce").dropna()
        try:
            wr = weighted_return(s)
            rs = wr / benchmark
            rows.append({"ticker": ticker, "weighted_return": float(wr), "relative_strength": float(rs)})
        except Exception as exc:
            skipped[ticker] = str(exc)

    if not rows:
        raise RuntimeError("No RS rows computed.")

    df = pd.DataFrame(rows)
    df["rs_rating"] = (df["relative_strength"].rank(pct=True, method="max") * 100.0).round(2)
    return df.sort_values("rs_rating", ascending=False).reset_index(drop=True), skipped


def evaluate_minervini(
    ticker: str,
    close_s: pd.Series,
    high_s: pd.Series,
    low_s: pd.Series,
    rs_rating: float,
) -> Dict[str, object]:
    c = pd.to_numeric(close_s, errors="coerce").dropna()
    h = pd.to_numeric(high_s, errors="coerce").dropna()
    l = pd.to_numeric(low_s, errors="coerce").dropna()
    df = pd.concat([c.rename("close"), h.rename("high"), l.rename("low")], axis=1).dropna()

    if df.shape[0] < 260:
        raise ValueError("insufficient_history")

    df["sma_50"] = df["close"].rolling(50).mean()
    df["sma_150"] = df["close"].rolling(150).mean()
    df["sma_200"] = df["close"].rolling(200).mean()

    current_close = float(df["close"].iloc[-1])
    sma50 = float(df["sma_50"].iloc[-1])
    sma150 = float(df["sma_150"].iloc[-1])
    sma200 = float(df["sma_200"].iloc[-1])
    sma200_20d_ago = float(df["sma_200"].iloc[-20])

    low_52w = float(df["low"].rolling(260).min().iloc[-1])
    high_52w = float(df["high"].rolling(260).max().iloc[-1])

    checks = {
        "c1_price_above_150_and_200": current_close > sma150 > sma200,
        "c2_150_above_200": sma150 > sma200,
        "c3_200_trending_up_1m": sma200 > sma200_20d_ago,
        "c4_50_above_150_and_200": sma50 > sma150 > sma200,
        "c5_price_above_50": current_close > sma50,
        "c6_price_30pct_above_52w_low": current_close >= 1.3 * low_52w,
        "c7_price_within_25pct_of_52w_high": current_close >= 0.75 * high_52w,
        "c8_rs_in_top_30pct": rs_rating >= 70.0,
    }
    passed = all(checks.values())

    return {
        "ticker": ticker,
        "rs_rating": float(rs_rating),
        "latest_close": current_close,
        "sma_50": sma50,
        "sma_150": sma150,
        "sma_200": sma200,
        "low_52w": low_52w,
        "high_52w": high_52w,
        "checks": checks,
        "passed": passed,
    }


def write_snapshot(
    output_path: Path,
    csv_path: Path,
    start_date: dt.date,
    end_date: dt.date,
    rs_top_cutoff: float,
    evaluated: List[Dict[str, object]],
    skipped: Dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    qualified = [r for r in evaluated if bool(r["passed"])]
    qualified = sorted(qualified, key=lambda r: float(r["rs_rating"]), reverse=True)

    if qualified:
        pd.DataFrame(qualified).to_csv(csv_path, index=False)
    else:
        pd.DataFrame(columns=["ticker"]).to_csv(csv_path, index=False)

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "date_range": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "source": "yfinance",
            "benchmark": SP500_INDEX,
        },
        "summary": {
            "evaluated_count": int(len(evaluated)),
            "qualified_count": int(len(qualified)),
            "skipped_count": int(len(skipped)),
            "rs_top_quantile": RS_TOP_QUANTILE,
            "rs_top_cutoff": float(rs_top_cutoff),
        },
        "qualified": qualified,
        "all_evaluated": evaluated,
        "skipped_tickers": skipped,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=LOOKBACK_DAYS)

    tickers = load_sp500_tickers()
    print(f"Loaded {len(tickers)} tickers from {TICKER_CACHE_PATH}")

    close_df = download_field(tickers, start_date, end_date, "Adj Close")
    high_df = download_field(tickers, start_date, end_date, "High")
    low_df = download_field(tickers, start_date, end_date, "Low")
    index_df = download_field([SP500_INDEX], start_date, end_date, "Adj Close")

    if close_df.empty or high_df.empty or low_df.empty or index_df.empty or SP500_INDEX not in index_df.columns:
        raise RuntimeError("Missing required downloaded data.")

    rs_df, rs_skipped = compute_rs_ratings(close_df, index_df[SP500_INDEX])
    rs_top_cutoff = float(rs_df["rs_rating"].quantile(RS_TOP_QUANTILE))
    rs_top = rs_df[rs_df["rs_rating"] >= rs_top_cutoff].copy()
    rs_map = dict(zip(rs_top["ticker"], rs_top["rs_rating"]))

    evaluated: List[Dict[str, object]] = []
    skipped = dict(rs_skipped)
    for ticker, rs_rating in rs_map.items():
        if ticker not in high_df.columns or ticker not in low_df.columns or ticker not in close_df.columns:
            skipped[ticker] = "missing_ohlc_columns"
            continue
        try:
            row = evaluate_minervini(ticker, close_df[ticker], high_df[ticker], low_df[ticker], float(rs_rating))
            evaluated.append(row)
        except Exception as exc:
            skipped[ticker] = str(exc)

    qualified = [r for r in evaluated if bool(r["passed"])]
    print(f"\nQualified stocks: {len(qualified)}")
    if qualified:
        print(pd.DataFrame(qualified).sort_values("rs_rating", ascending=False).head(25).to_string(index=False))

    write_snapshot(OUTPUT_JSON_PATH, OUTPUT_CSV_PATH, start_date, end_date, rs_top_cutoff, evaluated, skipped)
    print(f"\nSaved Minervini snapshot to: {OUTPUT_JSON_PATH}")
    print(f"Saved qualified CSV to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
