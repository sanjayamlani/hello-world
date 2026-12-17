"""Unified price + Greeks for European (analytic) and American (finite-difference) options."""
from __future__ import annotations

import numpy as np

from .models import binomial, black76

STYLES = ("European", "American")


def fd_greeks(pricer, F, K, T, r, sigma, is_call):
    """Bump-and-reprice Greeks for any scalar pricer(F, K, T, r, sigma, is_call)."""
    base = pricer(F, K, T, r, sigma, is_call)
    h = np.maximum(0.01 * np.asarray(F, dtype=float), 1e-4)
    up, dn = pricer(F + h, K, T, r, sigma, is_call), pricer(F - h, K, T, r, sigma, is_call)

    s_up, s_dn = sigma + 0.01, max(sigma - 0.01, 1e-6)
    vega = (pricer(F, K, T, r, s_up, is_call) - pricer(F, K, T, r, s_dn, is_call)) / (s_up - s_dn)

    dt = 1.0 / 365.0
    if T > dt:
        theta = (pricer(F, K, T - dt, r, sigma, is_call) - base) / dt
    elif T > 0:
        theta = (pricer(F, K, 0.0, r, sigma, is_call) - base) / T
    else:
        theta = 0.0

    dr = 1e-4
    rho = (pricer(F, K, T, r + dr, sigma, is_call) - pricer(F, K, T, r - dr, sigma, is_call)) / (2 * dr)

    return {
        "price": base,
        "delta": (up - dn) / (2 * h),
        "gamma": (up - 2 * base + dn) / h**2,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def option_metrics(F, K, T, r, sigma, is_call, style="European", steps=200):
    """Price and Greeks per barrel for a single option. F may be an array.

    American options use a control variate: Black-76 plus the difference between
    the American and European trees (same steps). The tree's odd/even oscillation
    largely cancels, which keeps Greeks such as gamma smooth.
    """
    euro = black76(F, K, T, r, sigma, is_call)
    if style == "European":
        return euro

    def tree(american):
        return lambda f, k, t, rr, s, c: binomial(f, k, t, rr, s, c, steps=steps, american=american)

    am = fd_greeks(tree(True), F, K, T, r, sigma, is_call)
    eu = fd_greeks(tree(False), F, K, T, r, sigma, is_call)
    out = {g: euro[g] + am[g] - eu[g] for g in euro}
    intrinsic = np.maximum((1 if is_call else -1) * (np.asarray(F, dtype=float) - K), 0.0)
    out["price"] = np.maximum(out["price"], intrinsic)  # never below early-exercise value
    if np.ndim(F) == 0:
        out = {g: float(v) for g, v in out.items()}
    return out


def option_price(F, K, T, r, sigma, is_call, style="European", steps=200):
    """Price per barrel; vectorised over F for charts."""
    if style == "European":
        return black76(F, K, T, r, sigma, is_call)["price"]
    euro = black76(F, K, T, r, sigma, is_call)["price"]
    am = binomial(F, K, T, r, sigma, is_call, steps=steps, american=True)
    eu = binomial(F, K, T, r, sigma, is_call, steps=steps, american=False)
    intrinsic = np.maximum((1 if is_call else -1) * (np.asarray(F, dtype=float) - K), 0.0)
    out = np.maximum(euro + am - eu, intrinsic)
    return float(out) if np.ndim(F) == 0 else out
