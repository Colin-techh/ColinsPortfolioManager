#!/usr/bin/env python3
"""
Run a fundamentals-based stock screener using Financial Modeling Prep (FMP).

What this gets:
- A universe of stocks that pass base filters (market cap, volume, sector, exchange, etc.).
- Per-ticker profitability and growth metrics from FMP ratio/growth endpoints.

What this data means / how to use it later:
- `ranked` is a weighted score table you can sort/filter in downstream scripts.
- `raw_metrics` preserves fetched fundamentals for audit/debug and custom models.
- `meta` and `criteria` explain exactly how ranking was produced for reproducibility.
"""

import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "fundamental_screener_snapshot.json"
FINVIZ_SNAPSHOT_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"
SP500_TICKERS_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"

FMP_BASE_URL = "https://financialmodelingprep.com/api/v3"
API_KEY = os.getenv("FMP_API_KEY", "demo")
REQUEST_TIMEOUT = 30
MAX_COMPANIES = 100

# Positive weights reward larger values; negative weights reward smaller values.
RANKING_CRITERIA = {
    "roe": 1.2,
    "roa": 1.1,
    "revenue_growth": 1.25,
    "net_income_growth": 1.10,
    "debt_ratio": -1.10,
}

# Base screener parameters used to build the initial universe.
SCREEN_PARAMS = {
    "marketCapMoreThan": 1_000_000_000,
    "betaMoreThan": 1,
    "volumeMoreThan": 10_000,
    "sector": "Technology",
    "exchange": "NASDAQ",
    "dividendMoreThan": 0,
    "limit": 1000,
}


def fmp_get(path: str, params: Dict[str, object]) -> object:
    req_params = dict(params)
    req_params["apikey"] = API_KEY
    url = f"{FMP_BASE_URL}/{path.lstrip('/')}"
    resp = requests.get(url, params=req_params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def safe_float(value: object) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_universe() -> List[Dict[str, object]]:
    data = fmp_get("stock-screener", SCREEN_PARAMS)
    if not isinstance(data, list):
        raise RuntimeError("Unexpected stock-screener response format.")
    return data


def fetch_universe_fallback() -> List[Dict[str, object]]:
    # Prefer locally curated Finviz growth tickers, then fall back to S&P 500 cache.
    if FINVIZ_SNAPSHOT_PATH.exists():
        with FINVIZ_SNAPSHOT_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tickers = [str(t).strip().upper() for t in payload.get("tickers", [])]
        tickers = [t for t in tickers if t]
        if tickers:
            return [{"symbol": t} for t in tickers]

    if SP500_TICKERS_PATH.exists():
        with SP500_TICKERS_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tickers = [str(t).strip().upper().replace(".", "-") for t in payload]
        tickers = [t for t in tickers if t]
        if tickers:
            return [{"symbol": t} for t in tickers]

    raise RuntimeError("No fallback universe available (missing finviz/sp500 local snapshots).")


def fetch_ticker_metrics(ticker: str) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    try:
        ratios = fmp_get(f"ratios/{ticker}", {})
        growth = fmp_get(f"financial-growth/{ticker}", {})
    except Exception as exc:
        return None, f"request_failed: {type(exc).__name__}"

    if not isinstance(ratios, list) or not ratios:
        return None, "missing_ratios"
    if not isinstance(growth, list) or not growth:
        return None, "missing_growth"

    r0 = ratios[0]
    g0 = growth[0]
    metrics = {
        "roe": safe_float(r0.get("returnOnEquity")),
        "roa": safe_float(r0.get("returnOnAssets")),
        "debt_ratio": safe_float(r0.get("debtRatio")),
        "revenue_growth": safe_float(g0.get("revenueGrowth")),
        "net_income_growth": safe_float(g0.get("netIncomeGrowth")),
    }
    return metrics, None


def fetch_ticker_metrics_yfinance(ticker: str) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    try:
        info = yf.Ticker(ticker).info
    except Exception as exc:
        return None, f"yf_request_failed: {type(exc).__name__}"

    metrics = {
        "roe": safe_float(info.get("returnOnEquity")),
        "roa": safe_float(info.get("returnOnAssets")),
        # yfinance often exposes debtToEquity (not always debtRatio).
        "debt_ratio": safe_float(info.get("debtToEquity")),
        "revenue_growth": safe_float(info.get("revenueGrowth")),
        "net_income_growth": safe_float(info.get("earningsGrowth")),
    }
    if all(v is None for v in metrics.values()):
        return None, "yf_missing_metrics"
    return metrics, None


def compute_ranked_table(raw_metrics: Dict[str, Dict[str, Optional[float]]]) -> pd.DataFrame:
    if not raw_metrics:
        return pd.DataFrame()

    df = pd.DataFrame.from_dict(raw_metrics, orient="index")
    df.index.name = "ticker"

    required_cols = [col for col in RANKING_CRITERIA.keys() if col in df.columns]
    if not required_cols:
        return pd.DataFrame()

    # Median imputation keeps each metric usable while avoiding dropping too many tickers.
    for col in required_cols:
        if df[col].notna().any():
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0

    # Normalize by absolute mean magnitude so different metrics are comparable.
    normalized = df.copy()
    for col in required_cols:
        mean_abs = float(df[col].abs().mean())
        denom = mean_abs if mean_abs > 0 else 1.0
        normalized[col] = df[col] / denom

    score = pd.Series(0.0, index=normalized.index)
    for col, weight in RANKING_CRITERIA.items():
        if col in normalized.columns:
            score += normalized[col] * float(weight)
    normalized["ranking_score"] = score

    ranked = normalized.sort_values("ranking_score", ascending=False).copy()
    ranked["rank"] = range(1, ranked.shape[0] + 1)
    return ranked


def write_snapshot(
    output_path: Path,
    universe: List[Dict[str, object]],
    raw_metrics: Dict[str, Dict[str, Optional[float]]],
    skipped: Dict[str, str],
    ranked: pd.DataFrame,
    source_mode: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ranked_records = []
    if not ranked.empty:
        for ticker, row in ranked.iterrows():
            ranked_records.append(
                {
                    "ticker": str(ticker),
                    "rank": int(row["rank"]),
                    "ranking_score": float(row["ranking_score"]),
                    "roe": float(row["roe"]),
                    "roa": float(row["roa"]),
                    "debt_ratio": float(row["debt_ratio"]),
                    "revenue_growth": float(row["revenue_growth"]),
                    "net_income_growth": float(row["net_income_growth"]),
                }
            )

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "source": "financialmodelingprep",
            "source_mode": source_mode,
            "api_key_mode": "demo" if API_KEY == "demo" else "env:FMP_API_KEY",
            "max_companies_processed": MAX_COMPANIES,
        },
        "screen_params": SCREEN_PARAMS,
        "criteria": RANKING_CRITERIA,
        "summary": {
            "universe_count": int(len(universe)),
            "metrics_count": int(len(raw_metrics)),
            "skipped_count": int(len(skipped)),
            "ranked_count": int(ranked.shape[0]),
        },
        "top_25": ranked_records[:25],
        "ranked": ranked_records,
        "raw_metrics": raw_metrics,
        "skipped_tickers": skipped,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    source_mode = "fmp"
    try:
        universe = fetch_universe()
    except Exception as exc:
        print(f"FMP universe fetch failed ({type(exc).__name__}). Falling back to local universe + yfinance.")
        universe = fetch_universe_fallback()
        source_mode = "yfinance_fallback"

    if not universe:
        raise RuntimeError("No companies returned from FMP stock screener.")

    tickers = [str(item.get("symbol", "")).strip().upper() for item in universe]
    tickers = [t for t in tickers if t]
    if not tickers:
        raise RuntimeError("No valid ticker symbols in FMP stock screener response.")

    selected = tickers[:MAX_COMPANIES]
    print(f"Universe size: {len(tickers)} | Processing first {len(selected)} tickers...")

    raw_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    skipped: Dict[str, str] = {}
    for i, ticker in enumerate(selected, start=1):
        print(f"Fetching fundamentals {i}/{len(selected)}: {ticker}")
        if source_mode == "fmp":
            metrics, err = fetch_ticker_metrics(ticker)
            if err:
                # Per-ticker fallback keeps run resilient if some FMP calls fail.
                metrics, err = fetch_ticker_metrics_yfinance(ticker)
        else:
            metrics, err = fetch_ticker_metrics_yfinance(ticker)

        if err:
            skipped[ticker] = err
            continue
        raw_metrics[ticker] = metrics or {}

    ranked = compute_ranked_table(raw_metrics)
    if ranked.empty:
        raise RuntimeError("No ranked rows computed. Check API key/quota and response fields.")

    print("\nTop 20 ranked fundamentals:")
    print(ranked.head(20).to_string())

    write_snapshot(OUTPUT_JSON_PATH, universe, raw_metrics, skipped, ranked, source_mode)
    print(f"\nSaved fundamentals snapshot to: {OUTPUT_JSON_PATH}")


if __name__ == "__main__":
    main()
