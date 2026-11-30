"""Option portfolios on Brent futures: legs, position Greeks, P&L, strategy templates."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from . import CONTRACT_SIZE
from .greeks import option_metrics, option_price

INSTRUMENTS = ("Call", "Put", "Future")
GREEKS = ("delta", "gamma", "vega", "theta", "rho")


@dataclass
class Leg:
    instrument: str          # "Call", "Put" or "Future"
    quantity: float          # lots; positive = long, negative = short
    expiry: date
    strike: float | None = None
    vol: float = 0.30        # decimal, per leg so a smile can be entered by hand
    style: str = "European"
    entry_price: float | None = None  # per barrel; None = mark at today's model price

    @property
    def is_option(self) -> bool:
        return self.instrument in ("Call", "Put")

    @property
    def is_call(self) -> bool:
        return self.instrument == "Call"

    def label(self) -> str:
        side = "Long" if self.quantity >= 0 else "Short"
        what = self.instrument if not self.is_option else f"{self.strike:g} {self.instrument}"
        return f"{side} {abs(self.quantity):g} × {what} {self.expiry:%d-%b-%y}"


def year_frac(start: date, end: date) -> float:
    return (end - start).days / 365.0


def leg_mark(leg: Leg, F, val_date: date, r: float, vol_shift: float = 0.0, steps: int = 200):
    """Model value per barrel (futures: the futures price). Vectorised over F."""
    if not leg.is_option:
        return np.asarray(F, dtype=float) if np.ndim(F) else float(F)
    T = year_frac(val_date, leg.expiry)
    sigma = max(leg.vol + vol_shift, 1e-4)
    return option_price(F, leg.strike, T, r, sigma, leg.is_call, leg.style, steps)


def resolve_entries(legs: list[Leg], F: float, val_date: date, r: float, steps: int = 200) -> list[Leg]:
    """Fill blank entry prices with today's model mark (so today's P&L starts at zero)."""
    return [leg if leg.entry_price is not None
            else replace(leg, entry_price=float(leg_mark(leg, F, val_date, r, steps=steps)))
            for leg in legs]


def leg_greeks(leg: Leg, F: float, val_date: date, r: float, steps: int = 200) -> dict:
    """Per-barrel price and Greeks for one unit of the leg."""
    if not leg.is_option:
        return {"price": F, "delta": 1.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
    T = year_frac(val_date, leg.expiry)
    return option_metrics(F, leg.strike, T, r, leg.vol, leg.is_call, leg.style, steps)


def scale_greeks(g: dict, quantity: float, size: int = CONTRACT_SIZE) -> dict:
    """Convert per-barrel Greeks into position terms a trader reads."""
    return {
        "delta_lots": g["delta"] * quantity,            # futures-equivalent lots
        "delta_bbl": g["delta"] * quantity * size,      # barrels
        "gamma_lots": g["gamma"] * quantity,            # change in lots delta per $1/bbl
        "vega_usd": g["vega"] * 0.01 * quantity * size, # $ per 1 vol point
        "theta_usd": g["theta"] / 365 * quantity * size,# $ per calendar day
        "rho_usd": g["rho"] * 0.01 * quantity * size,   # $ per 1% rate move
    }


def risk_report(legs: list[Leg], F: float, val_date: date, r: float,
                size: int = CONTRACT_SIZE, steps: int = 200) -> pd.DataFrame:
    """One row per leg with mark, P&L and position Greeks; totals in the final row."""
    rows = []
    for leg in resolve_entries(legs, F, val_date, r, steps):
        g = leg_greeks(leg, F, val_date, r, steps)
        premium = g["price"] * leg.quantity * size if leg.is_option else 0.0
        rows.append({
            "Leg": leg.label(),
            "Mark ($/bbl)": g["price"],
            "Entry ($/bbl)": leg.entry_price,
            "Premium ($)": premium,
            "P&L ($)": round((g["price"] - leg.entry_price) * leg.quantity * size, 6) + 0.0,
            **{k: v for k, v in scale_greeks(g, leg.quantity, size).items()},
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df[["Mark ($/bbl)", "Entry ($/bbl)"]] = df[["Mark ($/bbl)", "Entry ($/bbl)"]].astype(float)
        total = df.drop(columns=["Leg", "Mark ($/bbl)", "Entry ($/bbl)"]).sum()
        df = pd.concat([df, pd.DataFrame([{"Leg": "TOTAL", **total}])], ignore_index=True)
    return df


def portfolio_greek_curve(legs: list[Leg], F_grid, val_date: date, r: float,
                          size: int = CONTRACT_SIZE, steps: int = 200) -> dict:
    """Total position Greeks across a grid of futures prices (vectorised)."""
    F_grid = np.asarray(F_grid, dtype=float)
    totals = None
    for leg in legs:
        g = {k: np.broadcast_to(v, F_grid.shape) for k, v in leg_greeks(leg, F_grid, val_date, r, steps).items()}
        scaled = scale_greeks(g, leg.quantity, size)
        totals = scaled if totals is None else {k: totals[k] + scaled[k] for k in totals}
    return totals or {k: np.zeros_like(F_grid) for k in
                      ("delta_lots", "delta_bbl", "gamma_lots", "vega_usd", "theta_usd", "rho_usd")}


def portfolio_pnl(legs: list[Leg], F_grid, at_date: date, r: float, vol_shift: float = 0.0,
                  size: int = CONTRACT_SIZE, steps: int = 200) -> np.ndarray:
    """P&L ($) vs entry across a grid of futures prices at `at_date`. Legs must have entries."""
    F_grid = np.asarray(F_grid, dtype=float)
    total = np.zeros_like(F_grid)
    for leg in legs:
        mark = leg_mark(leg, F_grid, at_date, r, vol_shift, steps)
        total += (mark - leg.entry_price) * leg.quantity * size
    return total


# ---------------------------------------------------------------- templates

STRATEGIES = (
    "Long call", "Long put", "Bull call spread", "Bear put spread",
    "Long straddle", "Long strangle", "Collar (long futures)",
    "Long call butterfly", "Risk reversal", "Short iron condor",
)


def round_strike(x: float, tick: float = 0.5) -> float:
    return round(x / tick) * tick


def strategy_legs(name: str, F: float, expiry: date, vol: float, width: float = 5.0,
                  lots: float = 1.0, style: str = "European") -> list[Leg]:
    """Build legs for a named strategy centred on the at-the-money strike."""
    K = round_strike(F)
    w = width

    def opt(kind, qty, strike):
        return Leg(kind, qty * lots, expiry, round_strike(strike), vol, style)

    table = {
        "Long call": [opt("Call", 1, K)],
        "Long put": [opt("Put", 1, K)],
        "Bull call spread": [opt("Call", 1, K), opt("Call", -1, K + w)],
        "Bear put spread": [opt("Put", 1, K), opt("Put", -1, K - w)],
        "Long straddle": [opt("Call", 1, K), opt("Put", 1, K)],
        "Long strangle": [opt("Call", 1, K + w), opt("Put", 1, K - w)],
        "Collar (long futures)": [Leg("Future", lots, expiry, None, vol, style, entry_price=F),
                                  opt("Put", 1, K - w), opt("Call", -1, K + w)],
        "Long call butterfly": [opt("Call", 1, K - w), opt("Call", -2, K), opt("Call", 1, K + w)],
        "Risk reversal": [opt("Call", 1, K + w), opt("Put", -1, K - w)],
        "Short iron condor": [opt("Put", 1, K - 2 * w), opt("Put", -1, K - w),
                              opt("Call", -1, K + w), opt("Call", 1, K + 2 * w)],
    }
    if name not in table:
        raise ValueError(f"Unknown strategy: {name}")
    return table[name]


# ---------------------------------------------------------------- persistence

def legs_to_json(legs: list[Leg]) -> str:
    return json.dumps([{**asdict(l), "expiry": l.expiry.isoformat()} for l in legs], indent=2)


def legs_from_json(text: str) -> list[Leg]:
    return [Leg(**{**d, "expiry": date.fromisoformat(d["expiry"])}) for d in json.loads(text)]


def legs_to_frame(legs: list[Leg]) -> pd.DataFrame:
    """Editable table form (vol shown in %)."""
    return pd.DataFrame([{
        "Instrument": l.instrument, "Qty (lots)": l.quantity, "Strike": l.strike,
        "Expiry": l.expiry, "Vol %": l.vol * 100, "Style": l.style, "Entry $/bbl": l.entry_price,
    } for l in legs], columns=["Instrument", "Qty (lots)", "Strike", "Expiry", "Vol %", "Style", "Entry $/bbl"])


def _blank(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NaT or x == ""


def legs_from_frame(df: pd.DataFrame) -> tuple[list[Leg], list[str]]:
    """Parse the editable table; returns (valid legs, warnings for skipped rows)."""
    legs, warnings = [], []
    for i, row in df.reset_index(drop=True).iterrows():
        n = i + 1
        inst, qty, exp = row.get("Instrument"), row.get("Qty (lots)"), row.get("Expiry")
        if _blank(inst) and _blank(qty):
            continue
        if inst not in INSTRUMENTS or _blank(qty) or _blank(exp):
            warnings.append(f"Row {n}: needs an instrument, quantity and expiry, so it was skipped.")
            continue
        strike = None if _blank(row.get("Strike")) else float(row["Strike"])
        if inst != "Future" and (strike is None or strike <= 0):
            warnings.append(f"Row {n}: options need a positive strike, so it was skipped.")
            continue
        vol = row.get("Vol %")
        vol = 0.30 if _blank(vol) else float(vol) / 100
        if inst != "Future" and vol <= 0:
            warnings.append(f"Row {n}: volatility must be positive, so it was skipped.")
            continue
        style = row.get("Style") if row.get("Style") in ("European", "American") else "European"
        entry = None if _blank(row.get("Entry $/bbl")) else float(row["Entry $/bbl"])
        legs.append(Leg(inst, float(qty), pd.Timestamp(exp).date(), strike, vol, style, entry))
    return legs, warnings
