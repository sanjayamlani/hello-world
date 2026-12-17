"""Scenario analysis: price × vol P&L grids, breakevens, time decay."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import CONTRACT_SIZE
from .portfolio import Leg, portfolio_pnl


def pnl_grid(legs: list[Leg], F: float, val_date: date, r: float,
             price_moves_pct, vol_moves_pts, days_forward: int = 0,
             size: int = CONTRACT_SIZE, steps: int = 200) -> pd.DataFrame:
    """P&L ($) with rows = vol shift (points) and columns = futures move (%)."""
    at = val_date + timedelta(days=int(days_forward))
    prices = F * (1 + np.asarray(price_moves_pct, dtype=float) / 100)
    data = [portfolio_pnl(legs, prices, at, r, dv / 100, size, steps) for dv in vol_moves_pts]
    return pd.DataFrame(data, index=list(vol_moves_pts), columns=list(price_moves_pct))


def breakevens(x, y) -> list[float]:
    """Futures prices where P&L crosses zero (linear interpolation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for i in range(len(x) - 1):
        if y[i] == 0:
            out.append(float(x[i]))
        elif y[i] * y[i + 1] < 0:
            out.append(float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])))
    return out


def time_decay(legs: list[Leg], F: float, val_date: date, r: float, max_days: int,
               size: int = CONTRACT_SIZE, steps: int = 200) -> pd.DataFrame:
    """Portfolio P&L at an unchanged futures price as days pass."""
    days = np.unique(np.linspace(0, max(max_days, 1), min(max_days, 60) + 1).astype(int))
    pnl = [float(portfolio_pnl(legs, np.array([F]), val_date + timedelta(days=int(d)), r,
                               size=size, steps=steps)[0]) for d in days]
    return pd.DataFrame({"Days forward": days, "P&L ($)": pnl})
