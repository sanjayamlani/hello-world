"""Implied volatility from an observed option premium."""
from __future__ import annotations

from scipy.optimize import brentq

from .greeks import option_price

VOL_LO, VOL_HI = 1e-4, 5.0


def implied_vol(premium, F, K, T, r, is_call, style="European", steps=200):
    """Solve for the vol that reproduces `premium` (per barrel). Raises ValueError if impossible."""
    if T <= 0:
        raise ValueError("Option has expired: implied vol is undefined.")

    def f(sigma):
        return option_price(F, K, T, r, sigma, is_call, style, steps) - premium

    lo, hi = f(VOL_LO), f(VOL_HI)
    if lo > 0:
        raise ValueError(f"Premium is below the option's minimum value ({premium + lo:.4f}); "
                         "no volatility can produce it.")
    if hi < 0:
        raise ValueError("Premium is too high: it implies a volatility above 500%.")
    return brentq(f, VOL_LO, VOL_HI, xtol=1e-8)
