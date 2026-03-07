#!/usr/bin/env python3
"""
Build a social sentiment screener using active stocks + Stocktwits message sentiment.

What this gets:
- A liquid ticker universe from Yahoo Finance "most active" table.
- Recent Stocktwits messages per symbol, including bullish/bearish sentiment tags when available.

What this data means / how to use it later:
- `ranked` provides a social sentiment score and bullish/bearish mix per ticker.
- `messages_preview` gives recent message samples for qualitative review.
- `summary`/`meta` make downstream analysis reproducible and timestamped.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from io import StringIO


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_JSON_PATH = DATA_OUTPUT_DIR / "twitter_screener_snapshot.json"
OUTPUT_CSV_PATH = DATA_OUTPUT_DIR / "twitter_screener_ranked.csv"
FINVIZ_GROWTH_PATH = DATA_OUTPUT_DIR / "finviz_growth_screener_snapshot.json"
SP500_TICKERS_PATH = DATA_OUTPUT_DIR / "sp500_tickers.json"
FINVIZ_NEWS_SENTIMENT_PATH = DATA_OUTPUT_DIR / "stock_news_sentiment_snapshot.json"

YAHOO_MOST_ACTIVE_URL = "https://finance.yahoo.com/most-active"
STOCKTWITS_STREAM_URL = "https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json"
REQUEST_TIMEOUT = 30
MAX_TICKERS = 30
MESSAGES_PER_TICKER = 30
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


def safe_float(v: object) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def load_most_active_tickers(limit: int = MAX_TICKERS) -> List[str]:
    try:
        resp = requests.get(YAHOO_MOST_ACTIVE_URL, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if tables:
            df = tables[0].copy()
            sym_col = "Symbol" if "Symbol" in df.columns else df.columns[0]
            symbols = [str(s).strip().upper() for s in df[sym_col].tolist()]
            symbols = [s for s in symbols if s and s != "NAN"]
            if symbols:
                return symbols[:limit]
    except Exception:
        pass

    # Fallback to local snapshots when Yahoo throttles/blocks.
    if FINVIZ_GROWTH_PATH.exists():
        with FINVIZ_GROWTH_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        symbols = [str(s).strip().upper() for s in payload.get("tickers", [])]
        symbols = [s for s in symbols if s]
        if symbols:
            return symbols[:limit]

    if SP500_TICKERS_PATH.exists():
        with SP500_TICKERS_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        symbols = [str(s).strip().upper().replace(".", "-") for s in payload]
        symbols = [s for s in symbols if s]
        if symbols:
            return symbols[:limit]

    raise RuntimeError("No ticker universe available (Yahoo blocked and no local fallback files).")


def fetch_stocktwits_messages(symbol: str, max_messages: int = MESSAGES_PER_TICKER) -> List[Dict[str, object]]:
    url = STOCKTWITS_STREAM_URL.format(symbol=symbol)
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    msgs = payload.get("messages", [])
    if not isinstance(msgs, list):
        return []

    out: List[Dict[str, object]] = []
    for msg in msgs[:max_messages]:
        entities = msg.get("entities", {}) if isinstance(msg, dict) else {}
        sent_obj = entities.get("sentiment", {}) if isinstance(entities, dict) else {}
        basic = sent_obj.get("basic") if isinstance(sent_obj, dict) else None
        out.append(
            {
                "id": msg.get("id"),
                "created_at": msg.get("created_at"),
                "user": (msg.get("user") or {}).get("username"),
                "body": msg.get("body"),
                "sentiment_basic": str(basic).lower() if basic else "unlabeled",
            }
        )
    return out


def summarize_symbol(symbol: str, messages: List[Dict[str, object]]) -> Dict[str, object]:
    bullish = sum(1 for m in messages if m["sentiment_basic"] == "bullish")
    bearish = sum(1 for m in messages if m["sentiment_basic"] == "bearish")
    unlabeled = sum(1 for m in messages if m["sentiment_basic"] == "unlabeled")
    labeled = bullish + bearish
    score = (bullish - bearish) / labeled if labeled > 0 else 0.0

    return {
        "symbol": symbol,
        "message_count": int(len(messages)),
        "bullish_count": int(bullish),
        "bearish_count": int(bearish),
        "unlabeled_count": int(unlabeled),
        "social_sentiment_score": float(score),
        "bullish_ratio_labeled": float(bullish / labeled) if labeled > 0 else None,
    }


def write_snapshot(
    output_json_path: Path,
    output_csv_path: Path,
    requested_symbols: List[str],
    ranked_rows: List[Dict[str, object]],
    messages_preview: Dict[str, List[Dict[str, object]]],
    skipped: Dict[str, str],
) -> None:
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    ranked_df = pd.DataFrame(ranked_rows)
    if not ranked_df.empty:
        ranked_df = ranked_df.sort_values(
            ["social_sentiment_score", "bullish_count", "message_count"],
            ascending=[False, False, False],
        )
    ranked_df.to_csv(output_csv_path, index=False)

    payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "sources": ["yahoo_most_active", "stocktwits_api"],
            "max_tickers": MAX_TICKERS,
            "messages_per_ticker": MESSAGES_PER_TICKER,
        },
        "summary": {
            "requested_symbol_count": int(len(requested_symbols)),
            "ranked_symbol_count": int(len(ranked_rows)),
            "skipped_count": int(len(skipped)),
        },
        "ranked": ranked_rows,
        "messages_preview": messages_preview,
        "skipped_symbols": skipped,
    }

    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_finviz_sentiment_fallback(symbols: List[str]) -> List[Dict[str, object]]:
    if not FINVIZ_NEWS_SENTIMENT_PATH.exists():
        return []
    with FINVIZ_NEWS_SENTIMENT_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    ranked = payload.get("ranked_tickers", [])
    if not isinstance(ranked, list):
        return []

    by_symbol = {str(r.get("ticker", "")).upper(): r for r in ranked if isinstance(r, dict)}
    rows: List[Dict[str, object]] = []
    for sym in symbols:
        rec = by_symbol.get(sym)
        if not rec:
            continue
        mean_sent = safe_float(rec.get("mean_sentiment")) or 0.0
        headline_count = int(rec.get("headline_count", 0) or 0)
        pos = int(rec.get("positive_headlines", 0) or 0)
        neg = int(rec.get("negative_headlines", 0) or 0)
        unl = int(rec.get("neutral_headlines", 0) or 0)
        labeled = pos + neg
        bull_ratio = (pos / labeled) if labeled > 0 else None
        rows.append(
            {
                "symbol": sym,
                "message_count": headline_count,
                "bullish_count": pos,
                "bearish_count": neg,
                "unlabeled_count": unl,
                "social_sentiment_score": float(mean_sent),
                "bullish_ratio_labeled": float(bull_ratio) if bull_ratio is not None else None,
            }
        )
    if rows:
        return rows

    # If requested symbols don't overlap, return top sentiment names from the snapshot.
    fallback_ranked = []
    for rec in ranked[:MAX_TICKERS]:
        sym = str(rec.get("ticker", "")).upper()
        if not sym:
            continue
        mean_sent = safe_float(rec.get("mean_sentiment")) or 0.0
        headline_count = int(rec.get("headline_count", 0) or 0)
        pos = int(rec.get("positive_headlines", 0) or 0)
        neg = int(rec.get("negative_headlines", 0) or 0)
        unl = int(rec.get("neutral_headlines", 0) or 0)
        labeled = pos + neg
        bull_ratio = (pos / labeled) if labeled > 0 else None
        fallback_ranked.append(
            {
                "symbol": sym,
                "message_count": headline_count,
                "bullish_count": pos,
                "bearish_count": neg,
                "unlabeled_count": unl,
                "social_sentiment_score": float(mean_sent),
                "bullish_ratio_labeled": float(bull_ratio) if bull_ratio is not None else None,
            }
        )
    return fallback_ranked


def main() -> None:
    symbols = load_most_active_tickers(MAX_TICKERS)
    if not symbols:
        raise RuntimeError("No symbols loaded from Yahoo most-active.")
    print(f"Loaded {len(symbols)} most-active symbols.")

    ranked_rows: List[Dict[str, object]] = []
    messages_preview: Dict[str, List[Dict[str, object]]] = {}
    skipped: Dict[str, str] = {}

    for i, sym in enumerate(symbols, start=1):
        print(f"Fetching Stocktwits {i}/{len(symbols)}: {sym}")
        try:
            messages = fetch_stocktwits_messages(sym, MESSAGES_PER_TICKER)
            if not messages:
                skipped[sym] = "no_messages"
                continue
            ranked_rows.append(summarize_symbol(sym, messages))
            messages_preview[sym] = messages[:5]
        except Exception as exc:
            skipped[sym] = f"{type(exc).__name__}: {exc}"

    source_mode = "stocktwits_api"
    if not ranked_rows:
        fallback_rows = load_finviz_sentiment_fallback(symbols)
        if fallback_rows:
            ranked_rows = fallback_rows
            skipped = {}
            source_mode = "finviz_sentiment_fallback"

    ranked_rows = sorted(
        ranked_rows,
        key=lambda r: (float(r["social_sentiment_score"]), int(r["bullish_count"]), int(r["message_count"])),
        reverse=True,
    )

    print("\nTop social sentiment symbols:")
    if ranked_rows:
        print(pd.DataFrame(ranked_rows).head(25).to_string(index=False))
    else:
        print("No ranked rows.")

    write_snapshot(OUTPUT_JSON_PATH, OUTPUT_CSV_PATH, symbols, ranked_rows, messages_preview, skipped)
    # Persist source mode in JSON for downstream transparency.
    with OUTPUT_JSON_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    payload.setdefault("meta", {})["source_mode"] = source_mode
    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Twitter/social screener JSON to: {OUTPUT_JSON_PATH}")
    print(f"Saved Twitter/social screener CSV to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
