"""Optional market data: Brent prices from Alpha Vantage, and realised volatility.

Alpha Vantage's BRENT series is a daily *spot* price (EIA), not the ICE futures
curve and not option quotes, so treat it as a reference for the futures price
and for historical volatility. Set ALPHAVANTAGE_API_KEY or enter a key in the app.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

URL = "https://www.alphavantage.co/query"


def fetch_brent(api_key: str | None = None, timeout: float = 15.0) -> pd.Series:
    """Daily Brent prices (USD/bbl), oldest first. Raises RuntimeError on failure."""
    key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise RuntimeError("No Alpha Vantage API key provided.")
    query = urllib.parse.urlencode({"function": "BRENT", "interval": "daily", "apikey": key})
    try:
        with urllib.request.urlopen(f"{URL}?{query}", timeout=timeout) as resp:
            payload = json.load(resp)
    except Exception as exc:  # network, HTTP or JSON errors
        raise RuntimeError(f"Could not reach Alpha Vantage: {exc}") from exc
    return parse_brent(payload)


def parse_brent(payload: dict) -> pd.Series:
    rows = payload.get("data")
    if not rows:
        msg = payload.get("Note") or payload.get("Information") or payload.get("Error Message")
        raise RuntimeError(msg or "Alpha Vantage returned no data.")
    s = pd.Series({pd.Timestamp(r["date"]): pd.to_numeric(r["value"], errors="coerce") for r in rows})
    return s.dropna().sort_index()


def realized_vol(prices: pd.Series, window: int = 20, periods_per_year: int = 252) -> float:
    """Annualised close-to-close volatility over the last `window` returns (decimal)."""
    rets = np.log(prices).diff().dropna().tail(window)
    if len(rets) < 2:
        raise ValueError("Not enough data for realised volatility.")
    return float(rets.std(ddof=1) * np.sqrt(periods_per_year))
