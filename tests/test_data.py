import numpy as np
import pandas as pd
import pytest

from pricer.data import parse_brent, realized_vol


def test_parse_brent_sorts_and_drops_missing():
    s = parse_brent({"data": [{"date": "2026-11-27", "value": "74.1"},
                              {"date": "2026-11-26", "value": "."},
                              {"date": "2026-11-25", "value": "73.5"}]})
    assert list(s.values) == [73.5, 74.1]


def test_parse_brent_surfaces_api_message():
    with pytest.raises(RuntimeError, match="rate limit"):
        parse_brent({"Information": "rate limit reached"})


def test_realized_vol_recovers_known_vol():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.3 / np.sqrt(252), 5000)
    prices = pd.Series(75 * np.exp(np.cumsum(rets)))
    assert realized_vol(prices, window=5000) == pytest.approx(0.30, rel=0.03)
