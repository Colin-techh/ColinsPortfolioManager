#!/usr/bin/env python3
"""
Fetch TradingView technical signals using the TradingView scanner API.

What this gets:
- Per-ticker technical recommendation fields from TradingView (overall, MA, oscillators).
- Last price, change, and volume for each symbol.

What this data means / how to use it later:
- `rows` is the full per-ticker signal table for downstream filters/rankers.
- `summary` includes signal bucket counts to quickly assess market posture.
- `meta` captures source/columns so later scripts can reproduce this snapshot.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "tradingview_signals_snapshot.json"
OUTPUT_CSV_PATH = DATA_OUTPUT_DIR / "tradingview_signals_snapshot.csv"
FINVIZ_GROWTH_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"
SP500_TICKERS_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"

TV_SCAN_URL = "https://scanner.tradingview.com/america/scan"
REQUEST_TIMEOUT = 30
MAX_TICKERS = 50

TV_COLUMNS = [
    "name",
    "description",
    "close",
    "change",
    "volume",
    "Recommend.All",
    "Recommend.MA",
    "Recommend.Other",
]


def select_tickers() -> List[str]:
    if FINVIZ_GROWTH_PATH.exists():
        with FINVIZ_GROWTH_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        t = [str(x).strip().upper() for x in payload.get("tickers", [])]
        t = [x for x in t if x]
        if t:
            return t[:MAX_TICKERS]

    if SP500_TICKERS_PATH.exists():
        with SP500_TICKERS_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        t = [str(x).strip().upper().replace(".", "-") for x in payload]
        t = [x for x in t if x]
        if t:
            return t[:MAX_TICKERS]

    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "NFLX", "JPM"]


def tv_label(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    if score <= -0.5:
        return "STRONG_SELL"
    if score < -0.1:
        return "SELL"
    if score < 0.1:
        return "NEUTRAL"
    if score < 0.5:
        return "BUY"
    return "STRONG_BUY"


def safe_float(v: object) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def fetch_exchange_rows(tickers: List[str], exchange: str) -> List[Dict[str, object]]:
    tv_tickers = [f"{exchange}:{t}" for t in tickers]
    payload = {
        "symbols": {"tickers": tv_tickers, "query": {"types": []}},
        "columns": TV_COLUMNS,
    }
    resp = requests.post(TV_SCAN_URL, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        return []
    rows = data.get("data", [])
    if not isinstance(rows, list):
        return []
    return rows


def fetch_tradingview_signals(tickers: List[str]) -> List[Dict[str, object]]:
    # Try common US exchanges to maximize ticker coverage.
    exchanges = ["NASDAQ", "NYSE", "AMEX"]
    matched: Dict[str, Dict[str, object]] = {}

    for ex in exchanges:
        rows = fetch_exchange_rows(tickers, ex)
        for row in rows:
            s = str(row.get("s", ""))
            if ":" not in s:
                continue
            _, ticker = s.split(":", 1)
            if ticker in matched:
                continue
            vals = row.get("d", [])
            if not isinstance(vals, list):
                continue
            vmap = dict(zip(TV_COLUMNS, vals))
            rec_all = safe_float(vmap.get("Recommend.All"))
            rec_ma = safe_float(vmap.get("Recommend.MA"))
            rec_osc = safe_float(vmap.get("Recommend.Other"))
            matched[ticker] = {
                "ticker": ticker,
                "exchange": ex,
                "description": vmap.get("description"),
                "close": safe_float(vmap.get("close")),
                "change_percent": safe_float(vmap.get("change")),
                "volume": safe_float(vmap.get("volume")),
                "recommend_all": rec_all,
                "recommend_ma": rec_ma,
                "recommend_oscillators": rec_osc,
                "signal": tv_label(rec_all),
            }

    return [matched[t] for t in tickers if t in matched]


def write_snapshot(
    output_json_path: Path,
    output_csv_path: Path,
    requested_tickers: List[str],
    rows: List[Dict[str, object]],
) -> None:
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["signal", "recommend_all"], ascending=[False, False], na_position="last")
    df.to_csv(output_csv_path, index=False)

    summary_counts: Dict[str, int] = {}
    if not df.empty and "signal" in df.columns:
        counts = df["signal"].fillna("UNKNOWN").value_counts().to_dict()
        summary_counts = {str(k): int(v) for k, v in counts.items()}

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "source": "tradingview_scanner_api",
            "columns": TV_COLUMNS,
        },
        "summary": {
            "requested_ticker_count": int(len(requested_tickers)),
            "matched_ticker_count": int(len(rows)),
            "signal_counts": summary_counts,
        },
        "rows": rows,
    }

    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    tickers = select_tickers()
    print(f"Fetching TradingView signals for {len(tickers)} tickers...")
    rows = fetch_tradingview_signals(tickers)
    if not rows:
        raise RuntimeError("No TradingView rows matched requested tickers.")

    df = pd.DataFrame(rows).sort_values(["signal", "recommend_all"], ascending=[False, False], na_position="last")
    print("\nTop TradingView signals:")
    print(df.head(25).to_string(index=False))

    write_snapshot(OUTPUT_JSON_PATH, OUTPUT_CSV_PATH, tickers, rows)
    print(f"\nSaved TradingView JSON snapshot to: {OUTPUT_JSON_PATH}")
    print(f"Saved TradingView CSV snapshot to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
