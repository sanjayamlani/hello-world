"""Brent options pricer: Streamlit GUI.  Run with:  streamlit run app.py"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricer import CONTRACT_SIZE
from pricer.data import fetch_brent, realized_vol
from pricer.greeks import STYLES, option_metrics, option_price
from pricer.implied_vol import implied_vol
from pricer.portfolio import (INSTRUMENTS, STRATEGIES, legs_from_frame, legs_from_json,
                              legs_to_frame, legs_to_json, portfolio_greek_curve, portfolio_pnl, resolve_entries,
                              risk_report, scale_greeks, strategy_legs, year_frac)
from pricer.scenarios import breakevens, pnl_grid, time_decay

st.set_page_config(page_title="Brent Options Pricer", page_icon="🛢️", layout="wide")

GREEK_LABELS = {
    "price": "Premium ($/bbl)", "delta": "Delta", "gamma": "Gamma (per $1)",
    "vega": "Vega ($/bbl per vol pt)", "theta": "Theta ($/bbl per day)", "rho": "Rho ($/bbl per 1%)",
}


def per_unit(g: dict) -> dict:
    """Per-barrel Greeks in display units (vega per vol pt, theta per day, rho per 1%)."""
    return {"price": g["price"], "delta": g["delta"], "gamma": g["gamma"],
            "vega": g["vega"] / 100, "theta": g["theta"] / 365, "rho": g["rho"] / 100}


def usd(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def chart(fig: go.Figure, title: str, x: str, y: str, height: int = 380):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=height,
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ sidebar: market
with st.sidebar:
    st.header("Market")
    if "fut_price" not in st.session_state:
        st.session_state.fut_price = 75.00
    F = st.number_input("Brent futures price ($/bbl)", min_value=0.01, step=0.25,
                        format="%.2f", key="fut_price")
    val_date = st.date_input("Valuation date", value=date.today())
    r = st.number_input("Interest rate (%)", value=4.00, step=0.25, format="%.2f") / 100
    size = int(st.number_input("Contract size (bbl per lot)", value=CONTRACT_SIZE, step=100, min_value=1))
    steps = int(st.slider("Binomial steps (American)", 50, 800, 200, 50,
                          help="More steps = more accurate American prices, but slower."))

    with st.expander("Fetch Brent from Alpha Vantage"):
        st.caption("Daily **spot** Brent (EIA), not ICE futures or option quotes. "
                   "Use it as a reference price and for historical volatility.")
        key = st.text_input("API key", type="password",
                            help="Or set the ALPHAVANTAGE_API_KEY environment variable.")
        if st.button("Fetch"):
            try:
                st.session_state.brent = fetch_brent(key or None)
            except RuntimeError as e:
                st.error(str(e))
        if "brent" in st.session_state:
            s = st.session_state.brent
            st.metric(f"Brent spot {s.index[-1]:%d %b %Y}", f"${s.iloc[-1]:.2f}")
            try:
                st.write(f"Realised vol: 20d **{realized_vol(s, 20):.1%}**, "
                         f"60d **{realized_vol(s, 60):.1%}**")
            except ValueError:
                pass
            st.button("Use as futures price",
                      on_click=lambda: st.session_state.update(fut_price=float(round(s.iloc[-1], 2))))

st.title("🛢️ Brent Options Pricer")
st.caption(f"Black-76 for European options, binomial tree for American. "
           f"Options on ICE Brent futures, {size:,} bbl per lot.")

tab_single, tab_port, tab_scen = st.tabs(["Single option", "Portfolio", "Scenarios"])

# ------------------------------------------------------------------ single option
with tab_single:
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.radio("Type", ["Call", "Put"], horizontal=True)
    style = c1.selectbox("Exercise", STYLES)
    K = c2.number_input("Strike ($/bbl)", value=float(round(F * 2) / 2), min_value=0.01, step=0.5)
    expiry = c2.date_input("Expiry", value=val_date + timedelta(days=60), key="single_exp")
    vol = c3.number_input("Volatility (%)", value=30.0, min_value=0.1, step=0.5) / 100
    lots = c3.number_input("Lots (negative = short)", value=1.0, step=1.0)
    T = year_frac(val_date, expiry)
    c4.metric("Days to expiry", max((expiry - val_date).days, 0))
    c4.metric("Moneyness (F/K)", f"{F / K:.3f}")

    if T <= 0:
        st.warning("Expiry is on or before the valuation date: showing intrinsic value only.")

    g = option_metrics(F, K, T, r, vol, kind == "Call", style, steps)
    u = per_unit(g)
    pos = scale_greeks(g, lots, size)

    m = st.columns(6)
    m[0].metric("Premium $/bbl", f"{g['price']:.4f}")
    m[1].metric("Position value", usd(g["price"] * lots * size))
    m[2].metric("Delta (lots)", f"{pos['delta_lots']:+.3f}", help=f"{pos['delta_bbl']:+,.0f} bbl")
    m[3].metric("Gamma (lots/$)", f"{pos['gamma_lots']:+.4f}")
    m[4].metric("Vega ($/vol pt)", usd(pos["vega_usd"]))
    m[5].metric("Theta ($/day)", usd(pos["theta_usd"]))

    left, right = st.columns([5, 7])
    with left:
        st.subheader("Greeks")
        st.dataframe(pd.DataFrame({
            "Per barrel": [u[k] for k in GREEK_LABELS],
            "Position": [g["price"] * lots * size, pos["delta_lots"], pos["gamma_lots"],
                         pos["vega_usd"], pos["theta_usd"], pos["rho_usd"]],
            "Position units": ["$", "lots", "lots per $1", "$ per vol pt", "$ per day", "$ per 1%"],
        }, index=list(GREEK_LABELS.values())).style.format({"Per barrel": "{:.5f}", "Position": "{:,.4f}"}),
            width="stretch")

        st.subheader("Implied volatility")
        mkt = st.number_input("Market premium ($/bbl)", value=round(g["price"], 4),
                              min_value=0.0, step=0.01, format="%.4f")
        try:
            iv = implied_vol(mkt, F, K, T, r, kind == "Call", style, steps)
            st.success(f"Implied vol: **{iv:.2%}**")
        except ValueError as e:
            st.error(str(e))

    with right:
        which = st.selectbox("Chart against futures price", list(GREEK_LABELS),
                             format_func=GREEK_LABELS.get)
        grid = np.linspace(F * 0.7, F * 1.3, 61)
        horizons = [("Today", T)]
        if T > 0:
            horizons += [("Halfway to expiry", T / 2), ("1 day left", min(1 / 365, T))]
        fig = go.Figure()
        for name, t in horizons:
            ys = per_unit(option_metrics(grid, K, t, r, vol, kind == "Call", style, steps))[which]
            fig.add_scatter(x=grid, y=ys, name=name, mode="lines")
        if which == "price":
            intrinsic = np.maximum(grid - K, 0) if kind == "Call" else np.maximum(K - grid, 0)
            fig.add_scatter(x=grid, y=intrinsic, name="Intrinsic", line=dict(dash="dot", color="grey"))
        fig.add_vline(x=F, line_dash="dash", line_color="grey", annotation_text="F")
        fig.add_vline(x=K, line_dash="dot", line_color="orange", annotation_text="K")
        chart(fig, f"{GREEK_LABELS[which]} vs futures price", "Futures price ($/bbl)", GREEK_LABELS[which])

# ------------------------------------------------------------------ portfolio
if "legs_df" not in st.session_state:
    st.session_state.legs_df = legs_to_frame(
        strategy_legs("Bull call spread", 75.0, date.today() + timedelta(days=60), 0.30))
    st.session_state.editor_ver = 0


def set_legs(legs, append=False):
    new = legs_to_frame(legs)
    base = st.session_state.get("current_df", st.session_state.legs_df) if append else None
    st.session_state.legs_df = pd.concat([base, new], ignore_index=True) if append else new
    st.session_state.editor_ver += 1  # forces the editor to reload


with tab_port:
    with st.expander("➕ Add a strategy template", expanded=False):
        t1, t2, t3, t4, t5 = st.columns(5)
        strat = t1.selectbox("Strategy", STRATEGIES)
        t_exp = t2.date_input("Expiry", value=val_date + timedelta(days=60), key="tmpl_exp")
        t_vol = t3.number_input("Vol (%)", value=30.0, min_value=0.1, step=0.5, key="tmpl_vol") / 100
        t_width = t4.number_input("Strike width ($)", value=5.0, min_value=0.5, step=0.5)
        t_lots = t5.number_input("Lots", value=1.0, min_value=0.0, step=1.0, key="tmpl_lots")
        t_style = t1.selectbox("Exercise", STYLES, key="tmpl_style")
        st.caption(f"Strikes are centred on the at-the-money strike nearest ${F:.2f}, in $0.50 steps.")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("Add to portfolio", type="primary"):
            set_legs(strategy_legs(strat, F, t_exp, t_vol, t_width, t_lots, t_style), append=True)
            st.rerun()
        if b2.button("Replace portfolio"):
            set_legs(strategy_legs(strat, F, t_exp, t_vol, t_width, t_lots, t_style))
            st.rerun()

    st.subheader("Legs")
    st.caption("Edit cells directly; add or delete rows at the bottom of the table. "
               "Leave **Entry** blank to book at today's model price.")
    edited = st.data_editor(
        st.session_state.legs_df, key=f"legs_editor_{st.session_state.editor_ver}",
        num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "Instrument": st.column_config.SelectboxColumn(options=list(INSTRUMENTS), required=True),
            "Qty (lots)": st.column_config.NumberColumn(help="Positive = long, negative = short", step=1),
            "Strike": st.column_config.NumberColumn(format="%.2f", step=0.5),
            "Expiry": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Vol %": st.column_config.NumberColumn(format="%.1f", min_value=0.0, step=0.5),
            "Style": st.column_config.SelectboxColumn(options=list(STYLES)),
            "Entry $/bbl": st.column_config.NumberColumn(format="%.4f", help="Blank = today's model price"),
        })
    st.session_state.current_df = edited
    legs, warns = legs_from_frame(edited)
    for w in warns:
        st.warning(w)

    io1, io2, _ = st.columns([1, 2, 3])
    io1.download_button("💾 Save portfolio", legs_to_json(legs), "brent_portfolio.json",
                        "application/json", disabled=not legs)
    up = io2.file_uploader("Load portfolio", type="json", label_visibility="collapsed")
    if up is not None and st.session_state.get("loaded_file") != up.file_id:
        try:
            set_legs(legs_from_json(up.getvalue().decode()))
            st.session_state.loaded_file = up.file_id
            st.rerun()
        except Exception as e:  # bad file
            st.error(f"Could not read that file: {e}")

    if not legs:
        st.info("Add some legs to see risk and P&L.")
    else:
        rep = risk_report(legs, F, val_date, r, size, steps)
        tot = rep.iloc[-1]
        k = st.columns(6)
        k[0].metric("Net premium", usd(tot["Premium ($)"]), help="Positive = net debit paid")
        k[1].metric("P&L vs entry", usd(tot["P&L ($)"]))
        k[2].metric("Delta (lots)", f"{tot['delta_lots']:+.3f}", help=f"{tot['delta_bbl']:+,.0f} bbl")
        k[3].metric("Gamma (lots/$)", f"{tot['gamma_lots']:+.4f}")
        k[4].metric("Vega ($/vol pt)", usd(tot["vega_usd"]))
        k[5].metric("Theta ($/day)", usd(tot["theta_usd"]))

        st.dataframe(
            rep.rename(columns={"delta_lots": "Δ lots", "delta_bbl": "Δ bbl", "gamma_lots": "Γ lots/$",
                                "vega_usd": "Vega $/pt", "theta_usd": "Theta $/day", "rho_usd": "Rho $/1%"})
            .style.format({"Mark ($/bbl)": "{:.4f}", "Entry ($/bbl)": "{:.4f}", "Premium ($)": "{:,.0f}",
                           "P&L ($)": "{:,.0f}", "Δ lots": "{:+.3f}", "Δ bbl": "{:+,.0f}",
                           "Γ lots/$": "{:+.4f}", "Vega $/pt": "{:,.0f}", "Theta $/day": "{:,.0f}",
                           "Rho $/1%": "{:,.0f}"}, na_rep=""),
            width="stretch", hide_index=True)

        # Payoff chart
        booked = resolve_entries(legs, F, val_date, r, steps)
        last_exp = max(l.expiry for l in legs)
        first_exp = min(l.expiry for l in legs)
        max_days = max((last_exp - val_date).days, 0)
        default_days = min(max(((first_exp - val_date).days), 0), max_days)
        days_fwd = st.slider("Horizon (days forward)", 0, max(max_days, 1), default_days,
                             help="Defaults to the first expiry. Legs past expiry are valued at intrinsic.")
        horizon = val_date + timedelta(days=days_fwd)
        lo = min([F] + [l.strike for l in legs if l.strike]) * 0.75
        hi = max([F] + [l.strike for l in legs if l.strike]) * 1.25
        grid = np.linspace(lo, hi, 201)
        pnl_today = portfolio_pnl(booked, grid, val_date, r, size=size, steps=steps)
        pnl_h = portfolio_pnl(booked, grid, horizon, r, size=size, steps=steps)

        fig = go.Figure()
        fig.add_scatter(x=grid, y=pnl_today, name="Today", mode="lines")
        fig.add_scatter(x=grid, y=pnl_h, name=f"At {horizon:%d %b %Y}", mode="lines",
                        line=dict(width=3))
        fig.add_hline(y=0, line_color="grey")
        fig.add_vline(x=F, line_dash="dash", line_color="grey", annotation_text="F")
        bes = breakevens(grid, pnl_h)
        for b in bes:
            fig.add_vline(x=b, line_dash="dot", line_color="green")
        chart(fig, "Portfolio P&L vs futures price", "Futures price ($/bbl)", "P&L ($)", 420)
        s1, s2, s3 = st.columns(3)
        s1.metric(f"Breakevens at horizon", ", ".join(f"${b:.2f}" for b in bes) or "none in range")
        s2.metric("Max P&L in range", usd(pnl_h.max()))
        s3.metric("Min P&L in range", usd(pnl_h.min()))

# ------------------------------------------------------------------ scenarios
with tab_scen:
    if not legs:
        st.info("Build a portfolio on the Portfolio tab first.")
    else:
        booked = resolve_entries(legs, F, val_date, r, steps)
        max_days = max(max((l.expiry - val_date).days for l in legs), 0)

        st.subheader("P&L heatmap: futures move × vol shift")
        h1, h2, h3 = st.columns(3)
        pmax = h1.slider("Futures move range (±%)", 5, 50, 20, 5)
        vmax = h2.slider("Vol shift range (± pts)", 2, 30, 10, 2)
        hdays = h3.slider("Days forward", 0, max(max_days, 1), 0, key="heat_days")
        pm = np.linspace(-pmax, pmax, 9)
        vm = np.linspace(-vmax, vmax, 9)
        heat = pnl_grid(booked, F, val_date, r, pm, vm, hdays, size, steps)
        lim = float(np.abs(heat.values).max()) or 1.0
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=[f"{p:+.1f}%<br>${F * (1 + p / 100):.2f}" for p in pm],
            y=[f"{v:+.1f} pts" for v in vm], colorscale="RdYlGn", zmid=0, zmin=-lim, zmax=lim,
            text=[[usd(z) for z in row] for row in heat.values], texttemplate="%{text}",
            hovertemplate="Futures %{x}<br>Vol %{y}<br>P&L %{text}<extra></extra>",
            colorbar=dict(title="P&L $")))
        chart(fig, f"P&L in {hdays} days", "Futures move", "Vol shift", 480)

        st.subheader("Portfolio Greeks vs futures price")
        gsel = st.selectbox("Greek", ["delta_lots", "gamma_lots", "vega_usd", "theta_usd"],
                            format_func={"delta_lots": "Delta (lots)", "gamma_lots": "Gamma (lots/$)",
                                         "vega_usd": "Vega ($/vol pt)", "theta_usd": "Theta ($/day)"}.get)
        grid = np.linspace(F * 0.75, F * 1.25, 81)
        vals = portfolio_greek_curve(legs, grid, val_date, r, size, steps)[gsel]
        fig = go.Figure(go.Scatter(x=grid, y=vals, mode="lines", name=gsel))
        fig.add_vline(x=F, line_dash="dash", line_color="grey", annotation_text="F")
        fig.add_hline(y=0, line_color="grey")
        chart(fig, "Portfolio Greek profile (today)", "Futures price ($/bbl)", gsel)

        st.subheader("Time decay at unchanged futures price")
        td = time_decay(booked, F, val_date, r, max_days, size, steps)
        fig = go.Figure(go.Scatter(x=td["Days forward"], y=td["P&L ($)"], mode="lines+markers"))
        fig.add_hline(y=0, line_color="grey")
        chart(fig, f"P&L over time with Brent at ${F:.2f}", "Days forward", "P&L ($)")
