from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pricer.models import black76
from pricer.portfolio import (STRATEGIES, Leg, legs_from_frame, legs_from_json, legs_to_frame,
                              portfolio_greek_curve,
                              legs_to_json, portfolio_pnl, resolve_entries, risk_report,
                              strategy_legs)
from pricer.scenarios import breakevens, pnl_grid, time_decay

TODAY = date(2026, 12, 1)
EXP = TODAY + timedelta(days=73)
F, R = 75.0, 0.04


def test_report_totals_are_sum_of_legs():
    legs = strategy_legs("Short iron condor", F, EXP, 0.30)
    rep = risk_report(legs, F, TODAY, R)
    body, total = rep.iloc[:-1], rep.iloc[-1]
    for col in ["delta_lots", "gamma_lots", "vega_usd", "theta_usd", "rho_usd", "P&L ($)"]:
        assert total[col] == pytest.approx(body[col].sum())


def test_position_scaling():
    leg = Leg("Call", -3, EXP, 75.0, 0.30)
    rep = risk_report([leg], F, TODAY, R).iloc[0]
    g = black76(F, 75.0, 73 / 365, R, 0.30, True)
    assert rep["delta_lots"] == pytest.approx(-3 * g["delta"])
    assert rep["vega_usd"] == pytest.approx(-3 * g["vega"] * 0.01 * 1000)
    assert rep["theta_usd"] == pytest.approx(-3 * g["theta"] / 365 * 1000)
    assert rep["Premium ($)"] == pytest.approx(-3 * g["price"] * 1000)


def test_pnl_zero_today_when_entry_blank():
    legs = resolve_entries(strategy_legs("Long straddle", F, EXP, 0.3), F, TODAY, R)
    assert portfolio_pnl(legs, [F], TODAY, R)[0] == pytest.approx(0.0, abs=1e-9)


def test_futures_pnl_is_linear():
    legs = [Leg("Future", 2, EXP, entry_price=70.0)]
    assert portfolio_pnl(legs, [70, 75, 65], TODAY, R).tolist() == [0, 10_000, -10_000]


def test_long_call_breakeven_at_expiry():
    legs = resolve_entries([Leg("Call", 1, EXP, 75.0, 0.3)], F, TODAY, R)
    grid = np.linspace(50, 100, 1001)
    be = breakevens(grid, portfolio_pnl(legs, grid, EXP, R))
    assert be == [pytest.approx(75.0 + legs[0].entry_price, abs=1e-6)]


def test_straddle_delta_small_and_gamma_positive():
    tot = risk_report(strategy_legs("Long straddle", F, EXP, 0.3), F, TODAY, R).iloc[-1]
    assert abs(tot["delta_lots"]) < 0.1 and tot["gamma_lots"] > 0 and tot["theta_usd"] < 0


@pytest.mark.parametrize("name", STRATEGIES)
def test_all_templates_build_and_price(name):
    legs = strategy_legs(name, F, EXP, 0.3, width=5, lots=2)
    rep = risk_report(legs, F, TODAY, R)
    assert len(rep) == len(legs) + 1 and rep.notna()["delta_lots"].all()


def test_grid_shape_and_centre():
    legs = resolve_entries(strategy_legs("Bull call spread", F, EXP, 0.3), F, TODAY, R)
    g = pnl_grid(legs, F, TODAY, R, [-10, 0, 10], [-5, 0, 5])
    assert g.shape == (3, 3) and g.loc[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert g.loc[0, 10] > 0 > g.loc[0, -10]


def test_time_decay_long_option_loses():
    legs = resolve_entries([Leg("Call", 1, EXP, 75.0, 0.3)], F, TODAY, R)
    df = time_decay(legs, F, TODAY, R, 73)
    assert df["P&L ($)"].iloc[-1] < 0


def test_json_and_frame_round_trip():
    legs = strategy_legs("Collar (long futures)", F, EXP, 0.3, style="American")
    assert legs_from_json(legs_to_json(legs)) == legs
    parsed, warns = legs_from_frame(legs_to_frame(legs))
    assert parsed == legs and warns == []


def test_frame_parsing_skips_bad_rows():
    df = pd.DataFrame([
        {"Instrument": "Call", "Qty (lots)": 1, "Strike": None, "Expiry": EXP, "Vol %": 30},
        {"Instrument": None, "Qty (lots)": None},
        {"Instrument": "Put", "Qty (lots)": -1, "Strike": 70, "Expiry": pd.Timestamp(EXP), "Vol %": 28},
    ])
    legs, warns = legs_from_frame(df)
    assert len(legs) == 1 and legs[0].vol == pytest.approx(0.28) and len(warns) == 1


def test_greek_curve_matches_point_reports():
    legs = strategy_legs("Collar (long futures)", F, EXP, 0.3, style="American")
    grid = np.array([65.0, 75.0, 85.0])
    curve = portfolio_greek_curve(legs, grid, TODAY, R)
    for i, f in enumerate(grid):
        tot = risk_report(legs, f, TODAY, R).iloc[-1]
        for k in ("delta_lots", "gamma_lots", "vega_usd", "theta_usd"):
            assert curve[k][i] == pytest.approx(tot[k], rel=1e-9, abs=1e-9)
