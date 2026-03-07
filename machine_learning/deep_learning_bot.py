#!/usr/bin/env python3
"""
Train a sequence model on Yahoo price data and optionally route a trade to Alpaca.

What this script does:
- Downloads daily OHLCV data from yfinance for a symbol.
- Trains a neural-network style regressor to predict next-day close from recent close history.
- Produces a directional signal (buy/sell/hold) from the predicted vs current close.
- Saves a structured JSON snapshot for downstream automation.

How to use this with Alpaca:
- By default, this script is safe: it does NOT submit orders.
- Use `--submit-order` to enable order submission, and set env vars:
  `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, optionally `APCA_API_BASE_URL`.
"""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "data_output"
OUTPUT_PATH = OUTPUT_DIR / "deep_learning_bot_snapshot.json"

DEFAULT_LOOKBACK_DAYS = 730
DEFAULT_SEQUENCE_LEN = 20
DEFAULT_TEST_SIZE = 0.25
DEFAULT_HIDDEN = (64, 32)
DEFAULT_MAX_ITER = 400
DEFAULT_THRESHOLD = 0.002  # 0.2%
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

def fetch_price_history(symbol: str, lookback_days: int) -> pd.DataFrame:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=lookback_days)
    df = yf.download(
        tickers=symbol,
        start=start_date,
        end=end_date + dt.timedelta(days=1),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise RuntimeError(f"No data returned from yfinance for {symbol}.")
    return df


def get_close_series(df: pd.DataFrame) -> pd.Series:
    # yfinance may return a MultiIndex even for single tickers.
    if isinstance(df.columns, pd.MultiIndex):
        if ("Adj Close",) in df.columns:
            close = df[("Adj Close",)]
        elif ("Close",) in df.columns:
            close = df[("Close",)]
        elif "Adj Close" in df.columns.get_level_values(0):
            close = df["Adj Close"]
        elif "Close" in df.columns.get_level_values(0):
            close = df["Close"]
        else:
            raise RuntimeError("Could not find Close/Adj Close in downloaded data.")
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return pd.to_numeric(close, errors="coerce").dropna()

    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    if col not in df.columns:
        raise RuntimeError("Could not find Close/Adj Close in downloaded data.")
    return pd.to_numeric(df[col], errors="coerce").dropna()


def build_sequences(close: pd.Series, seq_len: int) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    values = close.values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled = scaler.fit_transform(values).flatten()

    X, y = [], []
    for i in range(len(scaled) - seq_len):
        X.append(scaled[i : i + seq_len])
        y.append(scaled[i + seq_len])

    if not X:
        raise RuntimeError("Not enough history to build training sequences.")
    return np.array(X), np.array(y), scaler


def train_model(X: np.ndarray, y: np.ndarray, test_size: float, random_state: int = 42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False, random_state=random_state
    )
    model = MLPRegressor(
        hidden_layer_sizes=DEFAULT_HIDDEN,
        activation="relu",
        solver="adam",
        max_iter=DEFAULT_MAX_ITER,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test) if len(X_test) > 0 else None
    return model, X_train, X_test, y_train, y_test, train_score, test_score


def inverse_scale(scaler: MinMaxScaler, value: float) -> float:
    return float(scaler.inverse_transform(np.array([[value]])).ravel()[0])


def generate_signal(current_price: float, predicted_price: float, threshold: float) -> Dict[str, object]:
    expected_return = (predicted_price - current_price) / current_price
    if expected_return > threshold:
        action = "buy"
    elif expected_return < -threshold:
        action = "sell"
    else:
        action = "hold"

    return {
        "action": action,
        "current_price": float(current_price),
        "predicted_next_close": float(predicted_price),
        "expected_return_pct": float(expected_return * 100.0),
        "threshold_pct": float(threshold * 100.0),
    }


def submit_alpaca_order(
    symbol: str,
    side: str,
    qty: float,
    order_type: str = "market",
    time_in_force: str = "gtc",
) -> Dict[str, object]:
    api_key = os.getenv("API_KEY")
    secret_key = os.getenv("SECRET_KEY")
    base_url = os.getenv("https://paper-api.alpaca.markets", "https://paper-api.alpaca.markets")

    if not api_key or not secret_key:
        raise RuntimeError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY environment variables.")

    headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
    payload = {
        "symbol": symbol,
        "qty": qty,
        "side": side,
        "type": order_type,
        "time_in_force": time_in_force,
    }
    resp = requests.post(f"{base_url}/v2/orders", json=payload, headers=headers, timeout=20)
    if not resp.ok:
        raise RuntimeError(f"Alpaca order failed: {resp.status_code} {resp.text}")
    return resp.json()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep learning trading signal bot (Yahoo + optional Alpaca).")
    parser.add_argument("--symbol", default="AAPL", help="Ticker symbol to model (default: AAPL).")
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS, help="History window in days.")
    parser.add_argument("--sequence-len", type=int, default=DEFAULT_SEQUENCE_LEN, help="Sequence length.")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Test split ratio.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Signal threshold as decimal return (0.002=0.2%%).",
    )
    parser.add_argument("--submit-order", action="store_true", help="Submit order to Alpaca if action is buy/sell.")
    parser.add_argument("--qty", type=float, default=1.0, help="Order quantity for Alpaca submission.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    history = fetch_price_history(args.symbol, args.lookback_days)
    close = get_close_series(history)
    X, y, scaler = build_sequences(close, args.sequence_len)
    model, X_train, X_test, y_train, y_test, train_score, test_score = train_model(X, y, args.test_size)

    latest_seq = X[-1].reshape(1, -1)
    pred_scaled = float(model.predict(latest_seq)[0])
    predicted_close = inverse_scale(scaler, pred_scaled)
    current_close = float(close.iloc[-1])

    signal = generate_signal(current_close, predicted_close, args.threshold)

    order_result = None
    order_error = None
    if args.submit_order and signal["action"] in {"buy", "sell"}:
        try:
            order_result = submit_alpaca_order(args.symbol, side=signal["action"], qty=args.qty)
        except Exception as exc:
            order_error = str(exc)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "symbol": args.symbol.upper(),
            "source": "yfinance",
            "model_type": "sklearn_mlp_regressor",
        },
        "config": {
            "lookback_days": args.lookback_days,
            "sequence_len": args.sequence_len,
            "test_size": args.test_size,
            "threshold_pct": args.threshold * 100.0,
            "submit_order": bool(args.submit_order),
            "qty": args.qty,
        },
        "metrics": {
            "train_r2": float(train_score),
            "test_r2": float(test_score) if test_score is not None else None,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "signal": signal,
        "alpaca_order": {
            "submitted": bool(order_result is not None),
            "result": order_result,
            "error": order_error,
        },
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    print("\nModel metrics:")
    print(
        {
            "train_r2": snapshot["metrics"]["train_r2"],
            "test_r2": snapshot["metrics"]["test_r2"],
            "train_samples": snapshot["metrics"]["train_samples"],
            "test_samples": snapshot["metrics"]["test_samples"],
        }
    )
    print("\nSignal:")
    print(snapshot["signal"])
    print(f"\nSaved snapshot to: {OUTPUT_PATH}")
    if args.submit_order:
        if order_result:
            print("Alpaca order submitted.")
        else:
            print(f"Alpaca order not submitted: {order_error or 'no trade action'}")


if __name__ == "__main__":
    main()
