#!/usr/bin/env python3
"""
Fetch S&P 500 tickers and print current RSI values.
"""

import datetime as dt
import json
import os
import sys
import time
from io import BytesIO
from typing import List
from urllib.request import Request, urlopen

import pandas as pd
try:
    import yfinance as yf
except ModuleNotFoundError:
    print("Missing dependency: yfinance")
    print("Install it with: python -m pip install yfinance")
    sys.exit(1)

UA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _read_html_with_headers(url: str) -> List[pd.DataFrame]:
    req = Request(url.strip(), headers=UA_HEADERS)
    with urlopen(req, timeout=30) as resp:
        html_bytes = resp.read()
    return pd.read_html(BytesIO(html_bytes))


def sp500_tickers() -> List[str]:
    sources = [
        ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
        ("https://www.slickcharts.com/sp500", "Symbol"),
    ]

    last_err = None
    for url, col in sources:
        try:
            df = _read_html_with_headers(url)[0]
            if col not in df.columns:
                for alt in ("Symbol", "Ticker"):
                    if alt in df.columns:
                        col = alt
                        break
            tickers = [str(t).strip().upper().replace(".", "-") for t in df[col].tolist()]
            tickers = [t for t in tickers if t and t != "NAN"]
            if len(tickers) >= 450:
                return tickers
            raise RuntimeError(f"Unexpected ticker count {len(tickers)} from {url}")
        except Exception as exc:
            print(f"Ticker source failed: {url} -> {type(exc).__name__}: {exc}")
            last_err = exc

    print(f"Warning: failed to fetch full S&P 500 list ({last_err}). Using fallback tickers.")
    return [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "JPM",
        "UNH", "XOM", "V", "LLY", "MA", "HD", "PG", "COST", "ABBV", "MRK",
    ]


def sp500_tickers_cached(cache_path: str = "sp500_tickers.json", max_age_days: int = 7) -> List[str]:
    if os.path.exists(cache_path):
        age_days = (time.time() - os.path.getmtime(cache_path)) / 86400.0
        if age_days <= max_age_days:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

    tickers = sp500_tickers()
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(tickers, f)
    return tickers


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    close = close.astype("float64")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(avg_gain != 0, 0.0)
    return rsi


def _extract_close_frame(data: pd.DataFrame, requested_tickers: List[str]) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        level0 = set(data.columns.get_level_values(0))
        level1 = set(data.columns.get_level_values(1))
        if "Close" in level0:
            closes = data["Close"]
        elif "Close" in level1:
            closes = data.xs("Close", axis=1, level=1, drop_level=True)
        else:
            raise RuntimeError("Could not find Close column in yfinance response.")
        return closes

    # Single ticker response with flat columns
    if "Close" in data.columns and len(requested_tickers) == 1:
        return pd.DataFrame({requested_tickers[0]: data["Close"]})

    raise RuntimeError("Unexpected yfinance data shape while extracting Close prices.")


def download_close_prices(
    tickers: List[str],
    start_date: dt.date,
    end_date: dt.date,
    batch_size: int = 100,
) -> pd.DataFrame:
    close_frames = []
    total = len(tickers)

    for i in range(0, total, batch_size):
        chunk = tickers[i : i + batch_size]
        chunk_label = f"{i + 1}-{min(i + batch_size, total)}"
        print(f"Downloading prices for tickers {chunk_label} of {total}...")
        data = yf.download(
            tickers=chunk,
            start=start_date,
            end=end_date + dt.timedelta(days=1),
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        closes = _extract_close_frame(data, chunk)
        if not closes.empty:
            close_frames.append(closes)

    if not close_frames:
        return pd.DataFrame()

    combined = pd.concat(close_frames, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined


def main() -> None:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=365)

    tickers = sp500_tickers_cached()
    print(f"Loaded {len(tickers)} S&P 500 tickers")

    closes = download_close_prices(tickers, start_date, end_date, batch_size=100)
    if closes.empty:
        raise RuntimeError("No data returned from yfinance.")

    rows = []
    for ticker in closes.columns:
        close = closes[ticker].dropna()
        if close.shape[0] < 15:
            continue
        rsi_series = rsi_wilder(close, period=14).dropna()
        if rsi_series.empty:
            continue
        rows.append(
            {
                "Ticker": ticker,
                "RSI14": float(rsi_series.iloc[-1]),
                "Close": float(close.iloc[-1]),
            }
        )

    if not rows:
        raise RuntimeError("Could not compute RSI for any ticker.")

    results = pd.DataFrame(rows).sort_values("RSI14")
    oversold = results[results["RSI14"] <= 30.0]["Ticker"].tolist()
    overbought = results[results["RSI14"] >= 70.0]["Ticker"].tolist()

    print("\nRSI (lowest to highest):")
    print(results.to_string(index=False, formatters={"RSI14": "{:.2f}".format, "Close": "{:.2f}".format}))

    print(f"\nOversold (RSI <= 30): {len(oversold)}")
    print(", ".join(oversold) if oversold else "None")

    print(f"\nOverbought (RSI >= 70): {len(overbought)}")
    print(", ".join(overbought) if overbought else "None")


if __name__ == "__main__":
    main()
