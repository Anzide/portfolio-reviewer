import json
import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from portfolio_reviewer.analytics.factors import (
    CORE_FACTORS,
    FactorCovariance,
    FactorCovarianceParams,
    FactorDef,
    FactorParams,
    FactorTarget,
    assign_factor_target,
    conditional_moves,
    estimate_factor_covariance,
    estimate_factor_model,
    factor_exposures,
    factor_label,
    newey_west_lags,
    ols_newey_west,
    variance_inflation,
)
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo

AS_OF = date(2026, 12, 11)
CORE = ["SPY", "IEF", "UUP", "GLD", "USO"]


# ---------------------------------------------------------------------------
# Synthetic data (deterministic; no random stream that could change)


def _noise(t: int, n: int, phase: float = 1.0) -> np.ndarray:
    i = np.arange(1, t + 1, dtype=float)[:, None]
    j = np.arange(1, n + 1, dtype=float)[None, :]
    return np.sin(i * (0.913 + 0.411 * j) + phase * j * j) + 0.5 * np.cos(
        0.0173 * i * i * j + phase
    )


def _orthonormal(t: int, n: int, phase: float = 1.0) -> np.ndarray:
    """Columns with zero mean, 1/T covariance exactly the identity."""
    z = _noise(t, n, phase)
    z = z - z.mean(axis=0)
    lz = np.linalg.cholesky(z.T @ z / t)
    return z @ np.linalg.inv(lz).T


def _factor_frame(t: int = 600, end: date = AS_OF, extra: tuple[str, ...] = ("SOXX",)):
    cols = CORE + list(extra)
    z = _orthonormal(t, len(cols))
    vols = np.array([0.012, 0.004, 0.005, 0.009, 0.02, 0.018][: len(cols)])
    x = z * vols + 2e-4
    idx = pd.bdate_range(end=end, periods=t)
    return pd.DataFrame(x, index=idx, columns=cols)


def _position_with_betas(factors: pd.DataFrame, betas: dict[str, float], resid_scale: float):
    """y = 1e-4 + X b + e with e orthogonal to a constant and every column of
    ``factors``, so OLS on any subset of those columns recovers ``betas`` exactly."""
    cols = list(betas)
    x = factors[cols].to_numpy()
    design = np.column_stack([np.ones(len(x)), factors.to_numpy()])
    raw = _noise(len(x), 1, phase=2.7)[:, 0]
    e = raw - design @ np.linalg.lstsq(design, raw, rcond=None)[0]
    e = e / e.std() * resid_scale
    y = 1e-4 + x @ np.array([betas[c] for c in cols]) + e
    return pd.Series(y, index=factors.index), e


def _info(symbol: str, **kw) -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        provenance=Provenance(source="test", fetched_at=datetime(2026, 12, 11, tzinfo=UTC)),
        **kw,
    )


def _no_nan_json(model) -> str:
    return json.dumps(model.model_dump(mode="json"), allow_nan=False)


# ---------------------------------------------------------------------------
# Factor set and mapping rule


def test_core_factor_set_and_labels():
    assert [f.proxy for f in CORE_FACTORS] == CORE
    assert factor_label("USO") == "Oil futures (USO)"
    assert factor_label("UUP", "zh") == "美元指数 DXY（UUP）"
    assert factor_label("SOXX") == "Semiconductors (SOXX)"
    assert factor_label("ABC") == "ABC"


@pytest.mark.parametrize(
    ("symbol", "info", "sector", "proxy", "rule"),
    [
        (
            "NVDA",
            _info(
                "NVDA",
                quote_type="EQUITY",
                asset_class="equity",
                sector="Technology",
                industry="Semiconductors",
            ),
            "SOXX",
            "SOXX",
            "industry",
        ),
        (
            "GOOG",
            _info(
                "GOOG",
                quote_type="EQUITY",
                asset_class="equity",
                sector="Communication Services",
                industry="Internet Content & Information",
            ),
            "XLC",
            "XLC",
            "sector",
        ),
        (
            "IBKR",
            _info(
                "IBKR",
                quote_type="EQUITY",
                asset_class="equity",
                sector="Financial Services",
                industry="Capital Markets",
            ),
            "XLF",
            "XLF",
            "sector",
        ),
        (
            "O",
            _info(
                "O",
                quote_type="EQUITY",
                asset_class="real_estate",
                sector="Real Estate",
                industry="REIT - Retail",
            ),
            "XLRE",
            "XLRE",
            "sector",
        ),
        (
            "SMH",
            _info("SMH", quote_type="ETF", asset_class="equity", fund_category="Technology"),
            "SOXX",
            "SOXX",
            "curated_fund",
        ),
        (
            "VGT",
            _info("VGT", quote_type="ETF", asset_class="equity", fund_category="Technology"),
            "XLK",
            "XLK",
            "fund_category",
        ),
        (
            "QQQ",
            _info("QQQ", quote_type="ETF", asset_class="equity", fund_category="Large Growth"),
            None,
            "SPY",
            "broad_fund",
        ),
        (
            "XYZ",
            _info("XYZ", quote_type="EQUITY", asset_class="equity"),
            None,
            "SPY",
            "unclassified",
        ),
        (
            "BND",
            _info(
                "BND", quote_type="ETF", asset_class="bond", fund_category="Intermediate Core Bond"
            ),
            None,
            None,
            "not_equity",
        ),
        (
            "GLDM",
            _info("GLDM", quote_type="ETF", asset_class="commodity:gold"),
            None,
            "GLD",
            "not_equity",
        ),
        ("ZZZ", None, None, None, "not_equity"),
    ],
)
def test_assign_factor_target_rules(symbol, info, sector, proxy, rule):
    t = assign_factor_target(symbol, info)
    assert (t.sector_etf, t.short_history_proxy, t.rule, t.cash_like) == (
        sector,
        proxy,
        rule,
        False,
    )


def test_assign_factor_target_special_cases():
    assert assign_factor_target("sgov", None).cash_like
    assert assign_factor_target("MMF", _info("MMF", asset_class="cash")).rule == "cash_like"
    gld = assign_factor_target("GLD", _info("GLD", asset_class="commodity:gold"))
    assert (gld.rule, gld.sector_etf) == ("is_factor", None)
    nvda = _info("NVDA", asset_class="equity", sector="Technology", industry="Semiconductors")
    t = assign_factor_target("NVDA", nvda, overrides={"nvda": "XLK"})
    assert (t.sector_etf, t.rule) == ("XLK", "override")
    t = assign_factor_target("NVDA", nvda, overrides={"NVDA": None})
    assert (t.sector_etf, t.short_history_proxy, t.rule) == (None, "SPY", "override")


# ---------------------------------------------------------------------------
# OLS and Newey-West


def test_newey_west_lag_rule():
    assert [newey_west_lags(n) for n in (252, 300, 504, 756)] == [4, 5, 5, 6]
    assert newey_west_lags(0) == 0


def test_newey_west_matches_research_fixture_j():
    # analytics-method.md 8.J and gap 2: statsmodels HAC(maxlags=5, use_correction=True).
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    y = 0.5 * x + rng.standard_normal(500) * (1 + abs(x))
    fit = ols_newey_west(y, x)
    assert fit.lags == 5
    assert fit.intercept_standard_error == pytest.approx(0.08604594, abs=5e-9)
    assert fit.standard_errors[0] == pytest.approx(0.11680161, abs=5e-9)


def test_newey_west_two_regressors_match_statsmodels():
    # Oracle: statsmodels 0.14 OLS(...).fit(cov_type="HAC",
    # cov_kwds={"maxlags": 5 (and 4), "use_correction": True}) on exactly this data.
    i = np.arange(1, 301, dtype=float)
    x1 = np.sin(0.37 * i) + 0.3 * np.cos(1.1 * i)
    x2 = np.cos(0.053 * i * i) + 0.2 * np.sin(0.9 * i)
    e = 0.5 * np.sin(2.3 * i + 0.7) * (1 + np.abs(x1)) + 0.2 * np.cos(0.017 * i * i)
    y = 0.3 + 1.2 * x1 - 0.4 * x2 + e
    fit = ols_newey_west(y, np.column_stack([x1, x2]))
    assert fit.lags == 5
    assert fit.intercept == pytest.approx(0.297735561272, abs=1e-10)
    assert fit.coefficients == pytest.approx([1.221020321958, -0.44013817645], abs=1e-10)
    assert fit.intercept_standard_error == pytest.approx(0.012110352828, abs=1e-10)
    assert fit.standard_errors == pytest.approx([0.021592331106, 0.044474180498], abs=1e-10)
    assert fit.r_squared == pytest.approx(0.6989686947316509, abs=1e-12)
    assert fit.adj_r_squared == pytest.approx(0.6969415478948271, abs=1e-12)
    assert fit.residual_std == pytest.approx(0.6322057631344629, abs=1e-12)
    assert fit.t_stats[0] == pytest.approx(1.221020321958 / 0.021592331106, rel=1e-9)
    fit4 = ols_newey_west(y, np.column_stack([x1, x2]), lags=4)
    assert fit4.standard_errors == pytest.approx([0.023815064757, 0.045008828532], abs=1e-10)


def test_ols_toy_regression_research_8d():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y = np.array([-3.1, -1.9, 0.2, 2.1, 2.7])
    fit = ols_newey_west(y, x, lags=0)
    assert fit.coefficients[0] == pytest.approx(1.56)
    assert fit.intercept == pytest.approx(0.0, abs=1e-12)
    assert fit.r_squared == pytest.approx(0.975)
    assert fit.residual_std**2 == pytest.approx(0.208)  # SSE 0.624 / (5 - 2)


def test_ols_exact_fit_has_no_t_stats_and_r2_one():
    # Research section 7: regressing SPY on a design that includes SPY gives
    # beta 1 and R^2 1; residual-free data must not produce exploding t-stats.
    f = _factor_frame(200)
    x = f[["SPY", "IEF", "GLD"]].to_numpy()
    fit = ols_newey_west(x[:, 0], x)
    assert fit.coefficients == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.exact_fit
    assert fit.t_stats == [None, None, None]


def test_ols_rejects_bad_input():
    with pytest.raises(ValueError, match="more than"):
        ols_newey_west(np.ones(2), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="rank"):
        ols_newey_west(np.arange(10.0), np.column_stack([np.arange(10.0), 2 * np.arange(10.0)]))
    with pytest.raises(ValueError, match="finite"):
        ols_newey_west(np.array([1.0, np.nan, 2, 3]), np.arange(4.0))


def test_variance_inflation_two_columns():
    z = _orthonormal(300, 2)
    rho = 0.8
    x = np.column_stack([z[:, 0], rho * z[:, 0] + math.sqrt(1 - rho**2) * z[:, 1]])
    assert variance_inflation(x) == pytest.approx([1 / (1 - rho**2)] * 2)
    assert variance_inflation(z[:, :1]) == pytest.approx([1.0])
    assert np.isinf(variance_inflation(np.column_stack([z[:, 0], z[:, 0]]))).all()


# ---------------------------------------------------------------------------
# estimate_factor_model


def _targets(**kw: FactorTarget) -> dict[str, FactorTarget]:
    return dict(kw)


NVDA_BETAS = {"SPY": 1.8, "IEF": -0.3, "UUP": 0.1, "GLD": 0.05, "USO": -0.02, "SOXX": 0.6}


def test_regression_recovers_betas_exactly_and_never_reports_alpha():
    f = _factor_frame(600)
    window = f.iloc[-504:]
    y_win, e = _position_with_betas(window, NVDA_BETAS, resid_scale=0.01)
    y = pd.Series(np.nan, index=f.index)
    y.iloc[:96] = 0.01 * np.sin(np.arange(96))  # outside the window: must not matter
    y.loc[window.index] = y_win
    targets = {
        "NVDA": FactorTarget(
            symbol="NVDA", sector_etf="SOXX", short_history_proxy="SOXX", rule="industry"
        )
    }
    rep = estimate_factor_model(pd.DataFrame({"NVDA": y}), f, AS_OF, targets=targets)
    m = rep.position("nvda")
    assert m is not None and m.method == "regression"
    assert m.beta_map() == pytest.approx(NVDA_BETAS, abs=1e-10)
    assert [b.factor for b in m.betas] == CORE + ["SOXX"]
    assert m.observations == 504
    assert m.window_start == window.index[0].date()
    assert m.window_end == AS_OF
    assert m.nw_lags == 5
    assert not m.low_confidence
    # Hand-checkable residual numbers: sqrt(SSE / (n - k)), k = 7.
    resid_daily = math.sqrt(float(e @ e) / (504 - 7))
    assert m.residual_volatility_daily == pytest.approx(resid_daily)
    assert m.residual_volatility == pytest.approx(resid_daily * math.sqrt(252))
    yc = y_win - y_win.mean()
    assert m.r_squared == pytest.approx(1 - float(e @ e) / float(yc @ yc))
    assert all(b.significant == (abs(b.t_stat) >= 2) for b in m.betas)
    dumped = _no_nan_json(rep)
    assert "alpha" not in dumped and "intercept" not in dumped
    assert rep.window == 504 and rep.min_obs == 126
    assert any(n.code == "unstable_betas" for n in rep.notes)


def test_rows_after_as_of_are_ignored():
    f = _factor_frame(600)
    y, _ = _position_with_betas(f, {"SPY": 1.1, "IEF": 0.2}, 0.008)
    as_of = f.index[-50].date()
    late = f.copy()
    late.iloc[-49:] = 0.5  # garbage after as_of
    rep = estimate_factor_model(pd.DataFrame({"ABC": y}), late, as_of)
    m = rep.position("ABC")
    assert m.window_end == as_of
    assert m.observations == 504


def test_positions_that_are_factors_cash_like_and_short_histories():
    f = _factor_frame(600)
    soxx_like, _ = _position_with_betas(f.iloc[-504:], {"SPY": 1.0, "SOXX": 0.5}, 0.01)
    pos = pd.DataFrame(index=f.index)
    pos["SPY"] = f["SPY"] * 0.0  # ignored: the factor frame wins for factor symbols
    pos["LOW"] = np.nan
    pos.loc[f.index[-80:], "LOW"] = soxx_like.iloc[-80:].to_numpy()
    pos["NEW"] = np.nan
    pos.loc[f.index[-40:], "NEW"] = soxx_like.iloc[-40:].to_numpy()
    pos["ORPHAN"] = np.nan
    pos.loc[f.index[-40:], "ORPHAN"] = soxx_like.iloc[-40:].to_numpy()
    targets = {
        "LOW": FactorTarget(
            symbol="LOW", sector_etf="SOXX", short_history_proxy="SOXX", rule="industry"
        ),
        "NEW": FactorTarget(
            symbol="NEW", sector_etf="SOXX", short_history_proxy="SOXX", rule="industry"
        ),
        "SGOV": FactorTarget(symbol="SGOV", cash_like=True, rule="cash_like"),
        "EMPTY": FactorTarget(symbol="EMPTY", rule="not_equity"),
    }
    rep = estimate_factor_model(pos, f, AS_OF, targets=targets)
    by = {p.symbol: p for p in rep.positions}
    assert by["SPY"].method == "is_factor" and by["SPY"].beta_map() == {"SPY": 1.0}
    assert by["SGOV"].method == "cash_like" and by["SGOV"].betas == []
    assert by["LOW"].method == "regression" and by["LOW"].low_confidence
    assert by["LOW"].observations == 80
    assert by["LOW"].beta_map()["SOXX"] == pytest.approx(0.5, abs=0.2)
    assert by["NEW"].method == "proxy" and by["NEW"].beta_map() == {"SOXX": 1.0}
    assert by["NEW"].residual_volatility is None
    assert (by["ORPHAN"].method, by["ORPHAN"].reason) == ("not_evaluated", "short_history")
    assert (by["EMPTY"].method, by["EMPTY"].reason) == ("not_evaluated", "no_history")
    codes = {n.code for n in rep.notes}
    assert {
        "low_confidence",
        "proxy",
        "not_evaluated.short_history",
        "not_evaluated.no_history",
    } <= codes
    _no_nan_json(rep)


def test_sector_without_data_is_dropped_and_stand_in_without_data_fails():
    f = _factor_frame(600, extra=())
    y, _ = _position_with_betas(f.iloc[-504:], {"SPY": 1.3, "GLD": 0.2}, 0.01)
    pos = pd.DataFrame({"ABC": y, "NEWCO": y.where(y.index >= y.index[-30])})
    targets = {
        s: FactorTarget(symbol=s, sector_etf="XLK", short_history_proxy="XLK", rule="sector")
        for s in ("ABC", "NEWCO")
    }
    rep = estimate_factor_model(pos, f, AS_OF, targets=targets, lang="zh")
    abc = rep.position("ABC")
    assert abc.method == "regression" and abc.sector_etf is None
    assert [b.factor for b in abc.betas] == CORE
    assert abc.beta_map()["SPY"] == pytest.approx(1.3, abs=1e-10)
    newco = rep.position("NEWCO")
    assert (newco.method, newco.reason, newco.proxy) == (
        "not_evaluated",
        "proxy_unavailable",
        "XLK",
    )
    sector_note = next(n for n in rep.notes if n.code == "sector_dropped")
    assert "XLK" in sector_note.message and "行业因子" in sector_note.message
    xlk = next(i for i in rep.factors if i.proxy == "XLK")
    assert (xlk.kind, xlk.available, xlk.observations) == ("sector", False, 0)


def test_market_factor_missing_means_no_regression():
    f = _factor_frame(600).drop(columns=["SPY"])
    y = f["IEF"] * 2 + 0.001 * np.sin(np.arange(len(f)))
    rep = estimate_factor_model(pd.DataFrame({"ABC": y}), f, AS_OF)
    m = rep.position("ABC")
    assert (m.method, m.reason) == ("not_evaluated", "market_factor_unavailable")
    assert {"factor_unavailable", "market_unavailable"} <= {n.code for n in rep.notes}


def test_added_factor_over_vif_limit_is_dropped():
    f = _factor_frame(600)
    f["QUAL"] = f["SPY"] * 0.97 + 0.0008 * _orthonormal(600, 1, phase=5.0)[:, 0]
    y, _ = _position_with_betas(f.iloc[-504:], {"SPY": 1.0, "IEF": 0.1}, 0.01)
    params = FactorParams(
        factors=[*CORE_FACTORS, FactorDef(key="QUALITY", proxy="QUAL", label={"en": "Quality"})]
    )
    rep = estimate_factor_model(pd.DataFrame({"ABC": y}), f, AS_OF, params)
    m = rep.position("ABC")
    assert "QUAL" not in m.beta_map()
    note = next(n for n in rep.notes if n.code == "extra_factor_vif")
    assert note.symbols == ["ABC"] and "QUAL" in note.message
    qual = next(i for i in rep.factors if i.proxy == "QUAL")
    assert qual.kind == "extra"


def test_high_vif_in_default_set_is_only_noted():
    f = _factor_frame(600)
    f["XLK"] = f["SPY"] * 1.1 + 0.002 * _orthonormal(600, 1, phase=3.3)[:, 0]
    y, _ = _position_with_betas(f.iloc[-504:], {"SPY": 0.9, "XLK": 0.4}, 0.01)
    t = {
        "ABC": FactorTarget(
            symbol="ABC", sector_etf="XLK", short_history_proxy="XLK", rule="sector"
        )
    }
    rep = estimate_factor_model(pd.DataFrame({"ABC": y}), f, AS_OF, targets=t)
    m = rep.position("ABC")
    assert m.beta_map()["XLK"] == pytest.approx(0.4, abs=1e-10)
    assert m.max_vif > 5
    assert any(n.code == "high_vif" for n in rep.notes)


def test_portfolio_exposures_in_fractions_of_net_liquidation():
    f = _factor_frame(600)
    y, _ = _position_with_betas(f.iloc[-504:], NVDA_BETAS, 0.01)
    targets = {
        "NVDA": FactorTarget(
            symbol="NVDA", sector_etf="SOXX", short_history_proxy="SOXX", rule="industry"
        ),
        "SGOV": FactorTarget(symbol="SGOV", cash_like=True, rule="cash_like"),
    }
    weights = {"NVDA": 0.30, "SPY": 0.20, "SGOV": 0.10, "MYSTERY": 0.05}
    rep = estimate_factor_model(
        pd.DataFrame({"NVDA": y, "SPY": f["SPY"]}),
        f,
        AS_OF,
        targets=targets,
        weights=weights,
        net_liquidation=200_000.0,
    )
    port = rep.portfolio
    exp = {e.factor: e for e in port.exposures}
    assert exp["SPY"].exposure == pytest.approx(0.30 * 1.8 + 0.20)
    assert exp["SPY"].exposure_base == pytest.approx((0.30 * 1.8 + 0.20) * 200_000)
    assert exp["SOXX"].exposure == pytest.approx(0.30 * 0.6)
    assert exp["IEF"].exposure == pytest.approx(0.30 * -0.3)
    assert [c.symbol for c in exp["SPY"].contributors] == ["NVDA", "SPY"]
    assert port.not_covered == ["MYSTERY"]
    assert port.covered_weight == pytest.approx(0.60)
    assert port.gross_weight == pytest.approx(0.65)
    assert {"exposure_uncovered", "partial_betas"} <= {n.code for n in rep.notes}
    # The standalone helper gives the same numbers.
    again = factor_exposures(rep, weights, 200_000.0)
    assert again.model_dump() == port.model_dump()
    _no_nan_json(rep)


def test_bad_inputs_raise():
    f = _factor_frame(300)
    with pytest.raises(ValueError, match="duplicate"):
        estimate_factor_model(
            pd.DataFrame({"A": f["SPY"]}),
            f,
            AS_OF,
            FactorParams(factors=[CORE_FACTORS[0], CORE_FACTORS[0]]),
        )
    with pytest.raises(ValueError, match="min_obs_low"):
        estimate_factor_model(
            pd.DataFrame({"A": f["SPY"]}), f, AS_OF, FactorParams(min_obs=50, min_obs_low=60)
        )


# ---------------------------------------------------------------------------
# Factor covariance and conditional moves


def test_conditional_moves_research_case_e():
    # sigma_SPY 0.16, sigma_IEF 0.07, rho -0.3 -> Cov -0.00336; SPY -20% => IEF +2.625%.
    cov = FactorCovariance.from_matrix(
        ["SPY", "IEF"], [[0.0256, -0.00336], [-0.00336, 0.0049]], AS_OF
    )
    moves = conditional_moves(cov, {"spy": -0.20})
    assert moves["SPY"] == -0.20
    assert moves["IEF"] == pytest.approx(0.02625)
    # Stock with beta_SPY 1.2, beta_IEF 0.5: isolated -24%, consistent -22.6875%.
    assert 1.2 * -0.20 == pytest.approx(-0.24)
    assert 1.2 * moves["SPY"] + 0.5 * moves["IEF"] == pytest.approx(-0.226875)


def test_conditional_moves_invariants():
    cov = FactorCovariance.from_matrix(
        ["A", "B", "C"],
        [[0.04, 0.0, 0.01], [0.0, 0.09, 0.0], [0.01, 0.0, 0.0225]],
        AS_OF,
    )
    moves = conditional_moves(cov, {"A": -0.1, "C": 0.05})
    assert (moves["A"], moves["C"]) == (-0.1, 0.05)  # shocked factors keep their values
    assert moves["B"] == 0.0  # no covariance with the shocked set -> no move
    assert conditional_moves(cov, {}) == {"A": 0.0, "B": 0.0, "C": 0.0}
    with pytest.raises(KeyError):
        conditional_moves(cov, {"XLK": -0.1})
    # Linear in the shock.
    half = conditional_moves(cov, {"A": -0.05})
    full = conditional_moves(cov, {"A": -0.10})
    assert full["C"] == pytest.approx(2 * half["C"])


def test_factor_covariance_sample_and_regression_fill():
    t = 1200
    sd = np.array([0.16, 0.07, 0.15])
    corr = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
    target = corr * np.outer(sd, sd)
    z = _orthonormal(t, 3)
    x = z @ np.linalg.cholesky(target / 252).T + 1e-4
    idx = pd.bdate_range(end=AS_OF, periods=t)
    f = pd.DataFrame(x, index=idx, columns=["SPY", "IEF", "GLD"])
    # XLC exists for the last 400 days only: 0.8 * SPY + 0.3 * IEF + a part
    # orthogonal to the factors on those days.
    tail = f.iloc[-400:]
    design = np.column_stack([np.ones(400), tail.to_numpy()])
    raw = _noise(400, 1, phase=4.1)[:, 0]
    e = raw - design @ np.linalg.lstsq(design, raw, rcond=None)[0]
    e = e / e.std() * 0.004
    f["XLC"] = np.nan
    f.loc[tail.index, "XLC"] = 0.8 * tail["SPY"] + 0.3 * tail["IEF"] + e
    f["XLRE"] = np.nan
    f.loc[f.index[-100:], "XLRE"] = f["SPY"].iloc[-100:]
    cov = estimate_factor_covariance(f, AS_OF)
    m = cov.frame()
    assert cov.symbols == ["GLD", "IEF", "SPY", "XLC"]
    assert cov.methods == {"GLD": "sample", "IEF": "sample", "SPY": "sample", "XLC": "regression"}
    assert cov.excluded == ["XLRE"]
    assert cov.observations == 1200
    core = m.loc[["SPY", "IEF", "GLD"], ["SPY", "IEF", "GLD"]].to_numpy()
    assert core == pytest.approx(target, abs=1e-12)
    b = np.array([0.8, 0.3, 0.0])
    sigma = target  # order SPY, IEF, GLD
    assert m.loc["XLC", "SPY"] == pytest.approx(b @ sigma[:, 0], abs=1e-12)
    assert m.loc["XLC", "IEF"] == pytest.approx(b @ sigma[:, 1], abs=1e-12)
    resid_var = float(e @ e) / 400 * 252
    assert m.loc["XLC", "XLC"] == pytest.approx(b @ sigma @ b + resid_var, abs=1e-12)
    assert np.linalg.eigvalsh(m.to_numpy()).min() > -1e-12
    codes = {n.code for n in cov.notes}
    assert {"cov_short_factor", "cov_factor_excluded"} <= codes
    _no_nan_json(cov)
    # Conditioning works through the filled factor as well.
    moves = conditional_moves(cov, {"SPY": -0.2})
    assert moves["XLC"] == pytest.approx(m.loc["XLC", "SPY"] / m.loc["SPY", "SPY"] * -0.2)


def test_factor_covariance_without_history_is_empty_not_an_error():
    idx = pd.bdate_range(end=AS_OF, periods=100)
    f = pd.DataFrame({"SPY": np.linspace(-0.01, 0.01, 100)}, index=idx)
    cov = estimate_factor_covariance(f, AS_OF, FactorCovarianceParams())
    assert cov.symbols == [] and cov.observations == 0
    assert cov.notes[0].code == "cov_unavailable"
    with pytest.raises(KeyError):
        conditional_moves(cov, {"SPY": -0.2})


# ---------------------------------------------------------------------------
# Review fixes


def test_held_sector_etf_is_listed_among_the_factors():
    # A sector ETF held directly gets beta 1 on itself; the report's factor list
    # must name it, so a caller building the covariance from it includes XLK.
    f = _factor_frame(600)
    f["XLK"] = f["SPY"] * 1.1 + 0.002 * _orthonormal(600, 1, phase=3.3)[:, 0]
    targets = {"XLK": assign_factor_target("XLK", None)}
    rep = estimate_factor_model(pd.DataFrame({"XLK": f["XLK"]}), f, AS_OF, targets=targets)
    assert rep.position("XLK").beta_map() == {"XLK": 1.0}
    xlk = next(i for i in rep.factors if i.proxy == "XLK")
    assert (xlk.kind, xlk.key, xlk.available, xlk.observations) == ("sector", "TECH", True, 504)


def test_added_factor_keeps_its_label_in_portfolio_exposures():
    f = _factor_frame(600)
    f["MTUM"] = 0.01 * _orthonormal(600, 1, phase=6.1)[:, 0]
    y, _ = _position_with_betas(f.iloc[-504:], {"SPY": 1.0, "MTUM": 0.4}, 0.01)
    mom = FactorDef(key="MOM", proxy="MTUM", label={"en": "Momentum (MTUM)", "zh": "动量（MTUM）"})
    params = FactorParams(factors=[*CORE_FACTORS, mom])
    rep = estimate_factor_model(
        pd.DataFrame({"ABC": y}), f, AS_OF, params, weights={"ABC": 0.5}, lang="zh"
    )
    exp = {e.factor: e for e in rep.portfolio.exposures}
    assert exp["MTUM"].exposure == pytest.approx(0.2, abs=1e-10)
    assert exp["MTUM"].label == "动量（MTUM）"
    assert exp["SPY"].label == "美国股市（SPY）"


def test_sec_sic_semiconductor_industry_maps_to_soxx():
    # SEC classification: sector from the SIC range, industry = SIC description.
    info = _info(
        "NVDA",
        quote_type="EQUITY",
        asset_class="equity",
        sector="Information Technology",
        industry="SEMICONDUCTORS & RELATED DEVICES",
        taxonomy="sic",
    )
    t = assign_factor_target("NVDA", info)
    assert (t.sector_etf, t.rule) == ("SOXX", "industry")


def test_failed_regression_is_not_reported_as_missing_history():
    # The market factor is flat over the position's 100 days: no regression is
    # possible, but the position does have 100 returns.
    f = _factor_frame(600)
    f.iloc[-100:, f.columns.get_loc("SPY")] = 0.001
    y = pd.Series(np.nan, index=f.index)
    y.iloc[-100:] = 0.01 * np.sin(np.arange(100) * 0.7)
    rep = estimate_factor_model(pd.DataFrame({"ABC": y}), f, AS_OF)
    m = rep.position("ABC")
    assert (m.method, m.reason, m.observations) == ("not_evaluated", "regression_failed", 100)
    note = next(n for n in rep.notes if n.symbols == ["ABC"])
    assert note.code == "not_evaluated.regression_failed"
    assert "100" in note.message


def test_factor_covariance_flags_stale_data():
    f = _factor_frame(900, end=date(2026, 11, 20))
    cov = estimate_factor_covariance(f, AS_OF, FactorCovarianceParams(min_obs=750))
    assert cov.symbols  # still computed
    stale = next(n for n in cov.notes if n.code == "stale_factors")
    assert "2026-11-20" in stale.message and "21" in stale.message


def test_foreign_position_is_converted_or_labelled():
    f = _factor_frame(600)
    i = np.arange(len(f), dtype=float)
    local = pd.Series(0.5 * f["SPY"].to_numpy() + 0.003 * np.sin(1.7 * i), index=f.index)
    fx_ret = 0.004 * np.cos(0.9 * i)
    levels = pd.Series(1.1 * np.cumprod(1 + fx_ret), index=f.index)
    levels = pd.concat([pd.Series([1.1], index=[f.index[0] - pd.Timedelta(days=3)]), levels])
    pos = pd.DataFrame({"EURS": local})
    rep = estimate_factor_model(
        pos, f, AS_OF, weights={"EURS": 0.1}, currencies={"EURS": "EUR"}, fx_rates={"EUR": levels}
    )
    usd = (1 + local) * (1 + pd.Series(fx_ret, index=f.index)) - 1
    ref = estimate_factor_model(pd.DataFrame({"EURS": usd}), f, AS_OF, weights={"EURS": 0.1})
    assert rep.position("EURS").beta_map() == pytest.approx(ref.position("EURS").beta_map())
    assert [n.symbols for n in rep.notes if n.code == "fx_converted"] == [["EURS"]]
    plain = estimate_factor_model(pos, f, AS_OF, weights={"EURS": 0.1}, currencies={"EURS": "EUR"})
    (note,) = [n for n in plain.notes if n.code == "foreign_currency"]
    assert note.symbols == ["EURS"] and note.weight == pytest.approx(0.1)
