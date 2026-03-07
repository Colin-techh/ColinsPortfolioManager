#!/usr/bin/env python3
"""
Scan S&P 500 tickers for RSI overbought/oversold.

- Tickers sourced from Wikipedia (no external tickers module)
- Prices via yfinance (no pandas_datareader get_data_yahoo)
- RSI computed locally (no external ta_functions module)
"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
from urllib.request import Request, urlopen


import pandas as pd
from urllib.request import Request, urlopen

import pandas as pd
from urllib.request import Request, urlopen
from io import BytesIO

UA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

def _read_html_with_headers(url: str) -> list[pd.DataFrame]:
    url = (url or "").strip()
    if not url:
        raise ValueError("Empty URL in sources list.")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(f"URL missing scheme (http/https): {url!r}")

    req = Request(url, headers=UA_HEADERS)
    with urlopen(req, timeout=20) as resp:
        html_bytes = resp.read()

    # IMPORTANT: wrap bytes so pandas doesn't treat them like a filepath
    return pd.read_html(BytesIO(html_bytes))

import os
import json
import time
import pandas as pd
from urllib.request import Request, urlopen




def sp500_tickers() -> list[str]:
    sources = [
        ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
        ("https://www.slickcharts.com/sp500", "Symbol"),
    ]

    last_err = None
    for url, col in sources:
        try:
            tables = _read_html_with_headers(url)
            df = tables[0]

            # normalize column name
            if col not in df.columns:
                for alt in ("Symbol", "Ticker"):
                    if alt in df.columns:
                        col = alt
                        break
                else:
                    raise KeyError(f"Could not find Symbol/Ticker column in {url}")

            tickers = df[col].astype(str).tolist()
            tickers = [t.replace(".", "-").strip().upper() for t in tickers]

            if len(tickers) >= 450:
                return tickers

            raise RuntimeError(f"Unexpected ticker count {len(tickers)} from {url}")

        except Exception as e:
            print(f"Ticker source failed: {url} -> {type(e).__name__}: {e}")
            last_err = e

    fallback = [
        "AAPL","MSFT","AMZN","NVDA","GOOGL","GOOG","META","BRK-B","LLY","AVGO",
        "JPM","V","XOM","UNH","MA","COST","HD","PG","ABBV","MRK","ADBE","CRM"
    ]
    print(f"Warning: failed to fetch S&P 500 tickers from the web ({last_err}).")
    print("Using a small built-in fallback list instead.")
    return fallback


def sp500_tickers_cached(cache_path: str = "sp500_tickers.json", max_age_days: int = 7) -> list[str]:
    cache_path = (cache_path or "").strip()
    if not cache_path:
        raise ValueError("cache_path cannot be empty (e.g., 'sp500_tickers.json').")

    if os.path.exists(cache_path):
        age_days = (time.time() - os.path.getmtime(cache_path)) / 86400
        if age_days <= max_age_days:
            with open(cache_path, "r") as f:
                return json.load(f)

    tickers = sp500_tickers()
    with open(cache_path, "w") as f:
        json.dump(tickers, f)
    return tickers


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """
    RSI using Wilder's smoothing (EMA with alpha = 1/period on gains/losses).
    Returns a Series aligned to `close`.
    """
    close = close.astype("float64")
    delta = close.diff()

    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Wilder smoothing is equivalent to an EMA with alpha=1/period (adjust=False).
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # If avg_loss is 0, RSI should be 100; if avg_gain is 0, RSI should be 0.
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(avg_gain != 0, 0.0)

    return rsi

def download_batch(tickers: list[str], start, end, batch_size: int) -> pd.DataFrame:
    res = []

    if isinstance(end, dt.date) and not isinstance(end, dt.datetime):
            end = end + dt.timedelta(days=1)
    
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i+batch_size]
        print(f"Downloading {i+1}-{min(i+batch_size, len(tickers))} / {len(tickers)}")

        df = yf.download(
            tickers=batch,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=False,      # IMPORTANT: avoid spawning lots of threads
            progress=False,
        )
        if df.empty:
            continue

        if isinstance(df.columns, pd.MultiIndex):
            closes = df.xs("Close", axis=1, level=1, drop_level=True)
        else:
            # single ticker in batch
            closes = pd.DataFrame({batch[0]: df["Close"]})

        res.append(closes)

    response = pd.concat(res, axis=1).sort_index()
    print(response)
    return response
def main():
    # Past year
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=365)

    tickers = sp500_tickers()
    print(f"Loaded {len(tickers)} S&P 500 tickers")

    oversold = []
    overbought = []

    # Download in one shot for speed; auto_adjust=True yields adjusted prices-like series
    # group_by="ticker" makes columns like ('AAPL','Close'), etc.
    # data = yf.download(
    #     tickers=tickers,
    #     start=start_date,
    #     end=end_date + dt.timedelta(days=1),  # include end_date
    #     interval="1d",
    #     auto_adjust=True,
    #     group_by="ticker",
    #     progress=False,
    # )
    data = download_batch(tickers, start_date, end_date, 100)
    if data.empty:
        raise RuntimeError("No data returned from yfinance. Check network / rate limiting.")

    # yfinance returns either:
    # - MultiIndex columns (ticker, field) when many tickers
    # - Single-level columns when one ticker
    # We handle the multi-ticker case robustly:
    closes = data

    # drop tickers that returned no data
    closes = closes.dropna(axis=1, how="all")

    print("Date range returned:", closes.index.min(), "->", closes.index.max())
    print(f"Have Close data for {closes.shape[1]} tickers")

    # Compute RSI + classification
    for ticker in closes.columns:
        try:
            close = closes[ticker].dropna()
            if close.shape[0] < 14 + 1:
                print(f"{ticker}: not enough data")
                continue

            rsi = rsi_wilder(close, period=14)
            mean_rsi = float(rsi.tail(14).mean())

            print(f"{ticker} has an RSI value of {mean_rsi:.2f}")

            if mean_rsi <= 30:
                oversold.append(ticker)
            elif mean_rsi >= 70:
                overbought.append(ticker)

        except Exception as e:
            print(f"Error processing {ticker}: {e}")

    print(f"\nOversold tickers ({len(oversold)}): {oversold}")
    print(f"Overbought tickers ({len(overbought)}): {overbought}")


if __name__ == "__main__":
    main()