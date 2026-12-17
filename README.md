# Brent Options Pricer

A Streamlit GUI for pricing options on ICE Brent futures, analysing their Greeks,
and building option portfolios.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`.

## Features

**Single option**
- Black-76 pricing for European options; a binomial tree for American exercise.
- Delta, gamma, vega, theta and rho, per barrel and for the whole position
  (lots, $ per vol point, $ per day, $ per 1% rates).
- Implied volatility from a market premium.
- Charts of premium or any Greek against the futures price, today, halfway to expiry and with 1 day left.

**Portfolio**
- An editable table of legs (calls, puts, futures; long or short; each with its own strike, expiry, vol and exercise style).
- One-click strategies: spreads, straddle, strangle, collar, butterfly, risk reversal, iron condor.
- Per-leg and total Greeks, net premium, P&L against entry, a P&L chart at any horizon, and breakevens.
- Save and load portfolios as JSON.

**Scenarios**
- A P&L heatmap of futures moves against vol shifts, at any number of days forward.
- Portfolio Greek profiles across futures prices.
- Time decay with the futures price unchanged.

**Market data (optional)**
- Fetches daily Brent prices from Alpha Vantage (set `ALPHAVANTAGE_API_KEY` or enter a key in the sidebar)
  and shows 20- and 60-day realised volatility. This is the EIA *spot* series, not the ICE futures
  curve or option quotes, so treat it as a reference.

## Conventions

- Prices in $/bbl; 1 lot = 1,000 bbl (adjustable in the sidebar).
- Time to expiry is ACT/365 from the valuation date to the option's expiry date.
- Vols are flat per leg; enter a different vol on each leg to approximate a smile.
- Leaving a leg's entry price blank books it at today's model value, so P&L starts at zero.
- American Greeks use a control variate (Black-76 + American tree − European tree), which
  removes the tree's odd/even oscillation from gamma and delta.

## Layout

```
app.py               Streamlit UI
pricer/models.py     Black-76 (with analytic Greeks) and the binomial tree
pricer/greeks.py     Unified price + Greeks for European/American
pricer/implied_vol.py
pricer/portfolio.py  Legs, position Greeks, P&L, strategy templates, JSON I/O
pricer/scenarios.py  Heatmap grids, breakevens, time decay
pricer/data.py       Alpha Vantage fetch, realised volatility
tests/               pytest suite
```
