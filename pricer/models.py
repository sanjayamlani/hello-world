"""Pricing models for options on futures.

Black-76 (European) with analytic Greeks, and a Cox-Ross-Rubinstein binomial
tree for American exercise. Futures have zero drift under the risk-neutral
measure, so the tree's up-probability is (1 - d) / (u - d).

Units: prices per barrel; T in years (ACT/365); r and sigma as decimals.
Greeks per barrel: vega per 1.00 vol, theta per year, rho per 1.00 rate.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _out(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


def black76(F, K, T, r, sigma, is_call):
    """Black-76 price and Greeks. Accepts scalars or numpy arrays (broadcast)."""
    F, K, T, r, sigma = (np.asarray(a, dtype=float) for a in (F, K, T, r, sigma))
    is_call = np.asarray(is_call, dtype=bool)
    F, K, T, r, sigma, is_call = np.broadcast_arrays(F, K, T, r, sigma, is_call)

    live = (T > 0) & (sigma > 0)
    Ts = np.where(live, T, 1.0)
    ss = np.where(live, sigma, 1.0)
    sqrtT = np.sqrt(Ts)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * ss**2 * Ts) / (ss * sqrtT)
    d2 = d1 - ss * sqrtT

    Tp = np.maximum(T, 0.0)
    df = np.exp(-r * Tp)
    pdf = norm.pdf(d1)

    call = df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    price = np.where(is_call, call, put)
    delta = np.where(is_call, df * norm.cdf(d1), -df * norm.cdf(-d1))
    gamma = df * pdf / (F * ss * sqrtT)
    vega = F * df * pdf * sqrtT
    theta = -F * df * pdf * ss / (2 * sqrtT) + r * price
    rho = -Tp * price

    # Expired or zero-vol: discounted intrinsic value.
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    dead_price = df * intrinsic
    itm = np.where(is_call, F > K, F < K)
    dead_delta = np.where(itm, np.where(is_call, df, -df), 0.0)

    return {
        "price": _out(np.where(live, price, dead_price)),
        "delta": _out(np.where(live, delta, dead_delta)),
        "gamma": _out(np.where(live, gamma, 0.0)),
        "vega": _out(np.where(live, vega, 0.0)),
        "theta": _out(np.where(live, theta, np.where(T > 0, r * dead_price, 0.0))),
        "rho": _out(np.where(live, rho, -Tp * dead_price)),
    }


def binomial(F, K, T, r, sigma, is_call, steps=200, american=True):
    """CRR binomial tree price for an option on a futures contract.

    F may be a scalar or a 1-D array (all prices are rolled back in one pass);
    K, T, r and sigma are scalars.
    """
    F_in = F
    F = np.atleast_1d(np.asarray(F, dtype=float))[:, None]
    sign = 1.0 if is_call else -1.0
    intrinsic = np.maximum(sign * (F[:, 0] - K), 0.0)

    if T <= 0:
        out = intrinsic
    elif sigma <= 0:
        euro = np.exp(-r * T) * intrinsic
        out = np.maximum(euro, intrinsic) if american else euro
    else:
        steps = max(int(steps), 1)
        dt = T / steps
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (1.0 - d) / (u - d)
        disc = np.exp(-r * dt)
        j = np.arange(steps + 1)
        values = np.maximum(sign * (F * u ** (2 * j - steps) - K), 0.0)
        for n in range(steps - 1, -1, -1):
            values = disc * (p * values[:, 1:] + (1.0 - p) * values[:, :-1])
            if american:
                jn = np.arange(n + 1)
                values = np.maximum(values, sign * (F * u ** (2 * jn - n) - K))
        out = values[:, 0]
    return float(out[0]) if np.ndim(F_in) == 0 else out
