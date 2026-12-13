"""European option pricing (Black-Scholes-Merton with a continuous dividend yield).

Used for delta-adjusted exposure, full repricing in stress scenarios and hedge
costing. Listed US equity options are American; for calls on non-dividend
payers the European value is exact, otherwise it is a lower bound that is close
except for deep in-the-money puts and calls just before an ex-dividend date.
Callers that show these numbers should say so.

All inputs are plain floats: ``spot`` and ``strike`` in price units, ``t`` in
years, ``vol`` annualized (0.25 = 25%), ``r`` and ``q`` continuously compounded.
Prices and greeks are per one unit of the underlying; multiply by the contract
multiplier and the number of contracts yourself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq
from scipy.stats import norm

from ..models import OptionRight

DAYS_PER_YEAR = 365.0
MIN_T = 1e-8  # below this the option is treated as expiring now


def year_fraction(as_of: date, expiry: date) -> float:
    """Calendar-day year fraction, floored at zero. An option is taken to live
    through its expiry date, so expiry day itself still has one day of time."""
    return max((expiry - as_of).days + 1, 0) / DAYS_PER_YEAR


def _intrinsic(right: OptionRight, spot: float, strike: float) -> float:
    return max(spot - strike, 0.0) if right is OptionRight.CALL else max(strike - spot, 0.0)


def _d1_d2(
    spot: float, strike: float, t: float, vol: float, r: float, q: float
) -> tuple[float, float]:
    sig_sqrt_t = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * vol * vol) * t) / sig_sqrt_t
    return d1, d1 - sig_sqrt_t


def bs_price(
    right: OptionRight,
    spot: float,
    strike: float,
    t: float,
    vol: float,
    r: float = 0.0,
    q: float = 0.0,
) -> float:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if t <= MIN_T or vol <= 0:
        # No time or no volatility: discounted intrinsic value of the forward.
        fwd_spot = spot * math.exp(-q * max(t, 0.0))
        disc_strike = strike * math.exp(-r * max(t, 0.0))
        return _intrinsic(right, fwd_spot, disc_strike)
    d1, d2 = _d1_d2(spot, strike, t, vol, r, q)
    if right is OptionRight.CALL:
        return spot * math.exp(-q * t) * norm.cdf(d1) - strike * math.exp(-r * t) * norm.cdf(d2)
    return strike * math.exp(-r * t) * norm.cdf(-d2) - spot * math.exp(-q * t) * norm.cdf(-d1)


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float  # per 1.00 move in spot
    gamma: float  # change in delta per 1.00 move in spot
    vega: float  # per 1.00 (100 vol points) change in vol; divide by 100 for one point
    theta: float  # per calendar day


def bs_greeks(
    right: OptionRight,
    spot: float,
    strike: float,
    t: float,
    vol: float,
    r: float = 0.0,
    q: float = 0.0,
) -> Greeks:
    price = bs_price(right, spot, strike, t, vol, r, q)
    if t <= MIN_T or vol <= 0:
        itm = spot > strike if right is OptionRight.CALL else spot < strike
        delta = (1.0 if right is OptionRight.CALL else -1.0) if itm else 0.0
        return Greeks(price=price, delta=delta, gamma=0.0, vega=0.0, theta=0.0)
    d1, d2 = _d1_d2(spot, strike, t, vol, r, q)
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    pdf = norm.pdf(d1)
    gamma = disc_q * pdf / (spot * vol * math.sqrt(t))
    vega = spot * disc_q * pdf * math.sqrt(t)
    decay = -spot * disc_q * pdf * vol / (2.0 * math.sqrt(t))
    if right is OptionRight.CALL:
        delta = disc_q * norm.cdf(d1)
        theta = decay - r * strike * disc_r * norm.cdf(d2) + q * spot * disc_q * norm.cdf(d1)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = decay + r * strike * disc_r * norm.cdf(-d2) - q * spot * disc_q * norm.cdf(-d1)
    return Greeks(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta / DAYS_PER_YEAR)


def implied_vol(
    right: OptionRight,
    price: float,
    spot: float,
    strike: float,
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    lo: float = 1e-4,
    hi: float = 5.0,
) -> float | None:
    """Volatility that reproduces ``price``, or ``None`` when no volatility in
    ``[lo, hi]`` can (price below the no-arbitrage floor, above the cap, or the
    option has expired)."""
    if t <= MIN_T or price <= 0 or spot <= 0 or strike <= 0:
        return None

    def diff(vol: float) -> float:
        return bs_price(right, spot, strike, t, vol, r, q) - price

    f_lo, f_hi = diff(lo), diff(hi)
    if f_lo > 0 or f_hi < 0:
        return None
    if f_lo == 0:
        return lo
    return float(brentq(diff, lo, hi, xtol=1e-8, maxiter=200))
