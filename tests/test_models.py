from datetime import date, timedelta

import numpy as np
import pytest

from pricer.greeks import fd_greeks, option_metrics
from pricer.implied_vol import implied_vol
from pricer.models import binomial, black76

F, K, T, R, VOL = 80.0, 82.0, 0.25, 0.04, 0.32


def test_hull_futures_put_example():
    # Hull, Options Futures & Other Derivatives: F=K=20, r=9%, vol=25%, 4 months -> put = 1.12
    assert black76(20, 20, 4 / 12, 0.09, 0.25, False)["price"] == pytest.approx(1.12, abs=0.005)


def test_put_call_parity():
    c = black76(F, K, T, R, VOL, True)["price"]
    p = black76(F, K, T, R, VOL, False)["price"]
    assert c - p == pytest.approx(np.exp(-R * T) * (F - K), abs=1e-10)


@pytest.mark.parametrize("is_call", [True, False])
def test_analytic_greeks_match_finite_differences(is_call):
    analytic = black76(F, K, T, R, VOL, is_call)
    numeric = fd_greeks(lambda *a: black76(*a)["price"], F, K, T, R, VOL, is_call)
    for g, tol in [("delta", 1e-4), ("gamma", 1e-4), ("vega", 1e-3), ("rho", 1e-3)]:
        assert numeric[g] == pytest.approx(analytic[g], abs=tol), g
    # one-day forward difference for theta is coarser
    assert numeric["theta"] == pytest.approx(analytic["theta"], rel=0.02)


def test_vectorised_matches_scalar():
    grid = np.array([60.0, 80.0, 100.0])
    vec = black76(grid, K, T, R, VOL, True)["price"]
    assert vec == pytest.approx([black76(f, K, T, R, VOL, True)["price"] for f in grid])


def test_expired_and_zero_vol_give_intrinsic():
    assert black76(90, 80, 0.0, R, VOL, True)["price"] == pytest.approx(10.0)
    assert black76(70, 80, 0.0, R, VOL, True)["price"] == 0.0
    assert black76(70, 80, T, R, 0.0, False)["price"] == pytest.approx(10 * np.exp(-R * T))


def test_european_tree_converges_to_black76():
    tree = binomial(F, K, T, R, VOL, False, steps=1000, american=False)
    assert tree == pytest.approx(black76(F, K, T, R, VOL, False)["price"], abs=0.01)


def test_american_at_least_european_and_intrinsic():
    deep_itm_put = binomial(60, 80, 1.0, 0.08, 0.3, False, steps=400)
    assert deep_itm_put >= black76(60, 80, 1.0, 0.08, 0.3, False)["price"]
    assert deep_itm_put >= 20.0


def test_american_greeks_are_close_to_european_for_otm_call():
    am = option_metrics(F, 90, T, R, VOL, True, "American", steps=400)
    eu = option_metrics(F, 90, T, R, VOL, True, "European")
    assert am["delta"] == pytest.approx(eu["delta"], abs=0.01)
    assert am["vega"] == pytest.approx(eu["vega"], rel=0.03)


@pytest.mark.parametrize("style", ["European", "American"])
def test_implied_vol_round_trip(style):
    from pricer.greeks import option_price
    prem = option_price(F, K, T, R, VOL, True, style)
    assert implied_vol(prem, F, K, T, R, True, style) == pytest.approx(VOL, abs=1e-5)


def test_implied_vol_rejects_impossible_premium():
    with pytest.raises(ValueError):
        implied_vol(0.5, 100, 80, T, R, True)  # below intrinsic
    with pytest.raises(ValueError):
        implied_vol(1.0, F, K, 0.0, R, True)   # expired


def test_vectorised_tree_matches_scalar():
    grid = np.array([60.0, 80.0, 100.0])
    vec = binomial(grid, K, T, R, VOL, False, steps=150)
    assert vec == pytest.approx([binomial(f, K, T, R, VOL, False, steps=150) for f in grid])


def test_american_gamma_is_smooth_and_close_to_european():
    # ATM put, modest rates: early exercise matters little, so gamma should be near Black-76
    am = option_metrics(75, 75, 60 / 365, R, 0.30, False, "American", steps=200)
    eu = option_metrics(75, 75, 60 / 365, R, 0.30, False, "European")
    assert am["gamma"] == pytest.approx(eu["gamma"], rel=0.05)
    grid = np.linspace(60, 90, 31)
    gam = option_metrics(grid, 75, 60 / 365, R, 0.30, False, "American", steps=200)["gamma"]
    assert np.all(gam > 0) and np.max(np.abs(np.diff(gam, 2))) < 0.01  # no zig-zag


def test_american_control_variate_price_close_to_fine_tree():
    fine = binomial(60, 80, 1.0, 0.08, 0.3, False, steps=2000)
    from pricer.greeks import option_price
    assert option_price(60, 80, 1.0, 0.08, 0.3, False, "American", steps=200) == pytest.approx(fine, abs=0.01)
