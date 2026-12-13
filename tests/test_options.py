import math
from datetime import date

import pytest

from portfolio_reviewer.analytics.options import (
    bs_greeks,
    bs_price,
    implied_vol,
    year_fraction,
)
from portfolio_reviewer.models import OptionRight

C, P = OptionRight.CALL, OptionRight.PUT


def test_textbook_values():
    # Hull, "Options, Futures and Other Derivatives", example with
    # S=42, K=40, r=10%, sigma=20%, T=0.5: call 4.76, put 0.81.
    assert bs_price(C, 42, 40, 0.5, 0.20, r=0.10) == pytest.approx(4.76, abs=0.005)
    assert bs_price(P, 42, 40, 0.5, 0.20, r=0.10) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    s, k, t, vol, r = 100.0, 95.0, 0.75, 0.3, 0.04
    lhs = bs_price(C, s, k, t, vol, r, q) - bs_price(P, s, k, t, vol, r, q)
    assert lhs == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-9)


def test_greeks_match_finite_differences():
    s, k, t, vol, r, q = 100.0, 105.0, 0.4, 0.28, 0.03, 0.01
    for right in (C, P):
        g = bs_greeks(right, s, k, t, vol, r, q)
        h = 1e-3
        up, dn = bs_price(right, s + h, k, t, vol, r, q), bs_price(right, s - h, k, t, vol, r, q)
        assert g.delta == pytest.approx((up - dn) / (2 * h), abs=1e-6)
        assert g.gamma == pytest.approx((up - 2 * g.price + dn) / h**2, abs=1e-4)
        v_up, v_dn = (
            bs_price(right, s, k, t, vol + h, r, q),
            bs_price(right, s, k, t, vol - h, r, q),
        )
        assert g.vega == pytest.approx((v_up - v_dn) / (2 * h), abs=1e-5)
        day = 1 / 365
        one_day_later = bs_price(right, s, k, t - day, vol, r, q)
        assert g.theta == pytest.approx(one_day_later - g.price, abs=2e-4)
    assert bs_greeks(C, s, k, t, vol).delta - bs_greeks(P, s, k, t, vol).delta == pytest.approx(1.0)


def test_expired_and_zero_vol_fall_back_to_intrinsic():
    assert bs_price(C, 110, 100, 0.0, 0.3) == 10.0
    assert bs_price(P, 110, 100, 0.0, 0.3) == 0.0
    assert bs_price(P, 90, 100, 0.5, 0.0) == 10.0
    g = bs_greeks(P, 90, 100, 0.0, 0.3)
    assert (g.delta, g.gamma, g.vega) == (-1.0, 0.0, 0.0)
    assert bs_greeks(C, 90, 100, 0.0, 0.3).delta == 0.0
    with pytest.raises(ValueError):
        bs_price(C, 0, 100, 1, 0.2)


def test_implied_vol_roundtrip_and_bounds():
    for right in (C, P):
        for vol in (0.08, 0.35, 1.2):
            price = bs_price(right, 100, 110, 0.5, vol, r=0.04, q=0.01)
            assert implied_vol(right, price, 100, 110, 0.5, r=0.04, q=0.01) == pytest.approx(
                vol, abs=1e-6
            )
    assert implied_vol(C, 0.0, 100, 110, 0.5) is None
    assert implied_vol(C, 20.0, 100, 110, 0.0) is None
    # Below intrinsic value: no volatility can produce it.
    assert implied_vol(C, 5.0, 120, 100, 0.5) is None
    # Above the spot price: impossible for a call.
    assert implied_vol(C, 150.0, 100, 110, 0.5) is None


def test_year_fraction():
    assert year_fraction(date(2026, 12, 12), date(2027, 12, 11)) == pytest.approx(1.0)
    assert year_fraction(date(2026, 12, 12), date(2026, 12, 12)) == pytest.approx(1 / 365)
    assert year_fraction(date(2026, 12, 12), date(2026, 12, 1)) == 0.0
