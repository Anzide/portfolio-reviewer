import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_reviewer.analytics.returns import ReturnsParams
from portfolio_reviewer.analytics.risk import (
    RiskParams,
    beta,
    compute_risk,
    correlation_distance,
    correlation_from_covariance,
    distance_threshold,
    hierarchical_clustering,
    ledoit_wolf,
    risk_decomposition,
    sample_covariance,
)

AS_OF = date(2026, 12, 11)
PPY = 252


# ---------------------------------------------------------------------------
# Synthetic data (deterministic, no random generator whose stream could change)


def _synthetic_returns(t: int = 251, n: int = 5) -> np.ndarray:
    """Fixture for the Ledoit-Wolf reference values below. The expected values
    were produced once from exactly this matrix with scikit-learn 1.x
    ``covariance.ledoit_wolf`` and PyPortfolioOpt 1.5
    ``CovarianceShrinkage.ledoit_wolf("constant_correlation")`` with its sample
    matrix replaced by the 1/T one."""
    i = np.arange(1, t + 1, dtype=float)[:, None]
    j = np.arange(1, n + 1, dtype=float)[None, :]
    market = 0.010 * np.sin(0.7 * i + 0.3) + 0.004 * np.cos(1.9 * i)
    idio = 0.008 * np.sin(i * (1.3 + 0.37 * j) + j * j) + 0.003 * np.cos(0.011 * i * i * j)
    return market * (0.5 + 0.3 * j) + idio


def _noise(t: int, n: int, phase: float = 1.0) -> np.ndarray:
    i = np.arange(1, t + 1, dtype=float)[:, None]
    j = np.arange(1, n + 1, dtype=float)[None, :]
    return np.sin(i * (0.913 + 0.411 * j) + phase * j * j) + 0.5 * np.cos(
        0.0173 * i * i * j + phase
    )


def _exact_returns(
    annual_cov: np.ndarray, symbols: list[str], t: int = 252, mean: float = 3e-4
) -> pd.DataFrame:
    """Daily returns whose 1/T sample covariance times 252 is exactly ``annual_cov``."""
    n = len(symbols)
    z = _noise(t, n)
    z = z - z.mean(axis=0)
    lz = np.linalg.cholesky(z.T @ z / t)
    z = z @ np.linalg.inv(lz).T  # now z'z/t = I
    x = z @ np.linalg.cholesky(annual_cov / PPY).T + mean
    idx = pd.bdate_range(end=AS_OF, periods=t)
    return pd.DataFrame(x, index=idx, columns=symbols)


def _cov(sd: list[float], corr: list[list[float]]) -> np.ndarray:
    s = np.array(sd)
    return np.array(corr) * np.outer(s, s)


# Section 8.B2 plus a benchmark: sigma (0.30, 0.30, 0.20, 0.20, SPY 0.16).
B2_SD = [0.30, 0.30, 0.20, 0.20, 0.16]
B2_CORR = [
    [1.0, 0.9, 0.2, 0.2, 0.6],
    [0.9, 1.0, 0.2, 0.2, 0.6],
    [0.2, 0.2, 1.0, 0.8, 0.3],
    [0.2, 0.2, 0.8, 1.0, 0.3],
    [0.6, 0.6, 0.3, 0.3, 1.0],
]


def _b2_returns() -> pd.DataFrame:
    return _exact_returns(_cov(B2_SD, B2_CORR), ["A", "B", "C", "D", "SPY"])


NO_SHRINK = RiskParams(shrinkage="none")


def _json_ok(report) -> dict:
    dumped = report.model_dump(mode="json")
    json.dumps(dumped, allow_nan=False)  # raises on NaN / infinity
    return dumped


# ---------------------------------------------------------------------------
# Ledoit-Wolf


IDENTITY_DELTA = 0.008430658600066863
IDENTITY_COV = [
    [7.561547689831344e-05, 4.800491065191463e-05, 6.538534673861209e-05,
     7.909539875003785e-05, 8.828664183169807e-05],
    [4.800491065191463e-05, 0.00010543207104692163, 8.713289507382034e-05,
     0.00010831192749949767, 0.00012204667488257596],
    [6.538534673861209e-05, 8.713289507382034e-05, 0.00015147934382202412,
     0.00013861508653747825, 0.0001620562571509505],
    [7.909539875003785e-05, 0.00010831192749949767, 0.00013861508653747825,
     0.00020644973115487665, 0.00019850384286098797],
    [8.828664183169807e-05, 0.00012204667488257596, 0.0001620562571509505,
     0.00019850384286098797, 0.0002735915885511],
]  # fmt: skip
CONST_CORR_DELTA = 0.1468715122677563
CONST_CORR_COV = [
    [7.487663924486773e-05, 5.044627232544148e-05, 6.723834458156906e-05,
     8.088849568484234e-05, 9.074919980989273e-05],
    [5.044627232544148e-05, 0.00010494674418227136, 8.796901759136784e-05,
     0.0001083863267277696, 0.00012251526659796724],
    [6.723834458156906e-05, 8.796901759136784e-05, 0.00015138552647670102,
     0.00013751377259501986, 0.0001604587126068855],
    [8.088849568484234e-05, 0.0001083863267277696, 0.00013751377259501986,
     0.00020682329067304392, 0.0001953681396901729],
    [9.074919980989273e-05, 0.00012251526659796724, 0.0001604587126068855,
     0.0001953681396901729, 0.00027453601089635183],
]  # fmt: skip


def test_ledoit_wolf_identity_target_matches_sklearn():
    res = ledoit_wolf(_synthetic_returns(), target="identity")
    assert res.shrinkage == pytest.approx(IDENTITY_DELTA, rel=1e-10)
    np.testing.assert_allclose(res.covariance.to_numpy(), IDENTITY_COV, rtol=1e-10, atol=0)


def test_ledoit_wolf_constant_correlation_matches_pyportfolioopt():
    x = _synthetic_returns()
    res = ledoit_wolf(pd.DataFrame(x, columns=list("VWXYZ")))
    assert res.shrinkage == pytest.approx(CONST_CORR_DELTA, rel=1e-10)
    np.testing.assert_allclose(res.covariance.to_numpy(), CONST_CORR_COV, rtol=1e-10, atol=0)
    assert list(res.covariance.columns) == list("VWXYZ")
    assert res.observations == 251
    # Target: sample variances on the diagonal, r-bar * s_i * s_j off it.
    s = res.sample.to_numpy()
    sd = np.sqrt(np.diag(s))
    f = res.target.to_numpy()
    np.testing.assert_allclose(np.diag(f), np.diag(s))
    assert f[0, 1] == pytest.approx(res.mean_correlation * sd[0] * sd[1])
    # 1/T convention.
    xc = x - x.mean(axis=0)
    np.testing.assert_allclose(s, xc.T @ xc / 251, rtol=1e-12)
    np.testing.assert_allclose(sample_covariance(x).to_numpy(), s, rtol=1e-12)


def test_ledoit_wolf_invariants():
    for target in ("constant_correlation", "identity"):
        res = ledoit_wolf(_synthetic_returns(120, 8), target=target)
        c = res.covariance.to_numpy()
        assert 0.0 <= res.shrinkage <= 1.0
        np.testing.assert_array_equal(c, c.T)
        assert np.linalg.eigvalsh(c).min() >= -1e-18


def test_ledoit_wolf_returns_sample_when_it_already_equals_the_target():
    # Equal pairwise correlations: S equals the constant-correlation target, delta = 0.
    corr = np.full((3, 3), 0.4) + 0.6 * np.eye(3)
    rets = _exact_returns(_cov([0.2, 0.3, 0.25], corr.tolist()), ["A", "B", "C"])
    res = ledoit_wolf(rets)
    assert res.shrinkage == 0.0
    np.testing.assert_allclose(res.covariance.to_numpy(), res.sample.to_numpy(), rtol=1e-12)
    assert res.mean_correlation == pytest.approx(0.4)
    # One asset: nothing to shrink.
    one = ledoit_wolf(rets[["A"]])
    assert one.shrinkage == 0.0
    assert one.covariance.iat[0, 0] == pytest.approx(0.2**2 / PPY, rel=1e-12)


def test_ledoit_wolf_zero_variance_column():
    x = _synthetic_returns(100, 3)
    x = np.column_stack([x, np.full(100, 0.00018)])  # a T-bill fund
    res = ledoit_wolf(x)
    c = res.covariance.to_numpy()
    assert np.isfinite(c).all()
    assert (c[3] == 0).all() and (c[:, 3] == 0).all()
    assert 0.0 <= res.shrinkage <= 1.0
    # r-bar ignores the flat column.
    ref = ledoit_wolf(x[:, :3])
    assert res.mean_correlation == pytest.approx(ref.mean_correlation)


def test_ledoit_wolf_rejects_missing_values():
    x = _synthetic_returns(50, 2)
    x[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ledoit_wolf(x)
    with pytest.raises(ValueError):
        ledoit_wolf(x[:1])
    with pytest.raises(ValueError, match="target"):
        ledoit_wolf(_synthetic_returns(50, 2), target="diagonal")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Decomposition (section 8.B, 8.B2) and invariants


def _cov_frame(sd, corr, symbols):
    return pd.DataFrame(_cov(sd, corr), index=symbols, columns=symbols)


def test_two_asset_case_b():
    cov = _cov_frame([0.20, 0.30], [[1.0, 0.5], [0.5, 1.0]], ["X", "Y"])
    d = risk_decomposition({"X": 0.6, "Y": 0.4}, cov)
    assert d.volatility == pytest.approx(0.207846, abs=1e-6)
    assert d.volatility**2 == pytest.approx(0.0432)
    assert d.marginal["X"] == pytest.approx(0.173205, abs=1e-6)
    assert d.marginal["Y"] == pytest.approx(0.259808, abs=1e-6)
    assert d.contribution["X"] == pytest.approx(0.103923, abs=1e-6)
    assert d.contribution["Y"] == pytest.approx(0.103923, abs=1e-6)
    assert d.contribution_pct["X"] == pytest.approx(0.5)
    assert d.diversification_ratio == pytest.approx(1.154701, abs=1e-6)


def test_four_asset_case_b2():
    sym = ["A", "B", "C", "D"]
    corr = [row[:4] for row in B2_CORR[:4]]
    cov = _cov_frame(B2_SD[:4], corr, sym)
    d = risk_decomposition(dict.fromkeys(sym, 0.25), cov)
    assert d.volatility == pytest.approx(0.190722, abs=1e-6)
    expected = [0.335052, 0.335052, 0.164948, 0.164948]
    assert [d.contribution_pct[s] for s in sym] == pytest.approx(expected, abs=1e-6)
    assert d.contribution_pct["A"] + d.contribution_pct["B"] == pytest.approx(0.6701, abs=1e-4)
    assert d.diversification_ratio == pytest.approx(1.3108, abs=1e-4)


def test_euler_and_scaling_invariants():
    sym = ["A", "B", "C", "D", "SPY"]
    cov = _cov_frame(B2_SD, B2_CORR, sym)
    w = {"A": 0.3, "B": -0.1, "C": 0.25, "D": 0.4, "SPY": -0.2}
    d = risk_decomposition(w, cov)
    assert sum(d.contribution.values()) == pytest.approx(d.volatility, abs=1e-12)
    assert sum(d.contribution_pct.values()) == pytest.approx(1.0, abs=1e-12)
    assert d.diversification_ratio >= 1.0  # with |w| it holds for shorts too
    d3 = risk_decomposition({k: 3 * v for k, v in w.items()}, cov)
    assert d3.volatility == pytest.approx(3 * d.volatility)
    for s in sym:
        assert d3.contribution[s] == pytest.approx(3 * d.contribution[s])
        assert d3.contribution_pct[s] == pytest.approx(d.contribution_pct[s])
    # Long-only: DR >= 1; single asset: DR = 1.
    assert risk_decomposition(dict.fromkeys(sym, 0.2), cov).diversification_ratio >= 1.0
    assert risk_decomposition({"C": 0.7}, cov).diversification_ratio == pytest.approx(1.0)


def test_zero_volatility_decomposition_is_undefined_not_nan():
    cov = pd.DataFrame([[0.0]], index=["SGOV"], columns=["SGOV"])
    d = risk_decomposition({"SGOV": 1.0}, cov)
    assert d.volatility == 0.0
    assert d.contribution == {"SGOV": None} and d.diversification_ratio is None
    with pytest.raises(ValueError, match="no covariance"):
        risk_decomposition({"XYZ": 1.0}, cov)


def test_beta_case_c():
    idx = pd.bdate_range("2026-12-01", periods=5)
    x = pd.Series([0.01, -0.02, 0.03, -0.01, 0.00], index=idx)
    y = pd.Series([0.015, -0.025, 0.04, -0.02, 0.005], index=idx)
    assert beta(y, x) == pytest.approx(1.364865, abs=1e-6)
    assert beta(y, x, min_obs=6) is None
    assert beta(y, pd.Series(0.001, index=idx)) is None  # flat benchmark


# ---------------------------------------------------------------------------
# Clustering


def test_distance_and_thresholds():
    assert distance_threshold(0.7) == pytest.approx(0.3873, abs=1e-4)
    assert distance_threshold(0.5) == pytest.approx(0.5)
    corr = pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]], index=["L", "H"], columns=["L", "H"])
    d = correlation_distance(corr)
    assert d.at["L", "H"] == pytest.approx(1.0)  # a perfect hedge is as far as it gets
    assert d.at["L", "L"] == 0.0


def test_b2_linkage_and_cuts():
    sym = ["A", "B", "C", "D"]
    corr = pd.DataFrame([row[:4] for row in B2_CORR[:4]], index=sym, columns=sym)
    tree = hierarchical_clustering(corr)
    expected = [[0, 1, 0.2236, 2], [2, 3, 0.3162, 2], [4, 5, 0.6325, 4]]
    np.testing.assert_allclose(tree.linkage, expected, atol=1e-4)
    assert tree.groups(0.5) == [["A", "B"], ["C", "D"]]  # d* = 0.5
    assert tree.groups(0.7) == [["A", "B"], ["C", "D"]]  # d* = 0.3873 > 0.3162
    # d* = 0.30 <=> rho* = 1 - 2 * 0.09 = 0.82: C-D (rho 0.8) splits.
    assert tree.groups(0.82) == [["A", "B"], ["C"], ["D"]]
    assert set(tree.order) == set(sym)


def test_hedge_never_merges_and_duplicate_merges_at_zero():
    corr = pd.DataFrame(
        [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]],
        index=["L", "H", "L2"],
        columns=["L", "H", "L2"],
    )
    tree = hierarchical_clustering(corr)
    assert tree.linkage[0, 2] == pytest.approx(0.0)  # duplicate joins at d = 0
    assert tree.linkage[-1, 2] == pytest.approx(1.0)  # the hedge only at d = 1
    assert tree.groups(-0.999) == [["H"], ["L", "L2"]]
    assert tree.groups(-1.0) == [["H", "L", "L2"]]
    assert hierarchical_clustering(corr.iloc[:1, :1]).groups(0.7) == [["L"]]
    assert hierarchical_clustering(corr.iloc[:0, :0]).groups(0.7) == []


def test_correlation_from_covariance_marks_flat_assets_undefined():
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.0]], index=["SPY", "SGOV"], columns=["SPY", "SGOV"])
    corr = correlation_from_covariance(cov)
    assert corr.at["SPY", "SPY"] == 1.0
    assert np.isnan(corr.at["SGOV", "SGOV"]) and np.isnan(corr.at["SPY", "SGOV"])


# ---------------------------------------------------------------------------
# compute_risk


def test_compute_risk_b2_end_to_end():
    rets = _b2_returns()
    w = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    r = compute_risk(w, rets.drop(columns="SPY"), rets["SPY"], AS_OF, NO_SHRINK)
    _json_ok(r)
    assert r.volatility == pytest.approx(0.190722, abs=1e-6)
    assert r.typical_monthly_move == pytest.approx(0.190722 / math.sqrt(12), abs=1e-6)
    assert r.diversification_ratio == pytest.approx(1.3108, abs=1e-4)
    # beta_i = rho_i * sigma_i / 0.16: A, B 1.125; C, D 0.375; portfolio 0.75.
    betas = {p.symbol: p.beta for p in r.positions}
    assert betas["A"] == pytest.approx(1.125) and betas["C"] == pytest.approx(0.375)
    assert r.beta == pytest.approx(0.75)
    assert r.benchmark_volatility == pytest.approx(0.16)
    pct = {p.symbol: p.contribution_pct for p in r.positions}
    assert pct["A"] == pytest.approx(0.335052, abs=1e-6)
    assert sum(p.contribution for p in r.positions) == pytest.approx(r.volatility, abs=1e-12)
    # Positions are listed by risk contribution.
    assert {p.symbol for p in r.positions[:2]} == {"A", "B"}
    # "Effectively one bet" at 0.7: {A, B} with 50% of weight, 67.01% of risk.
    assert [c.members for c in r.clusters] == [["A", "B"], ["C", "D"]]
    top = r.clusters[0]
    assert (top.id, top.weight, top.gross_weight) == (1, 0.5, 0.5)
    assert top.risk_share == pytest.approx(0.6701, abs=1e-4)
    assert top.mean_correlation == pytest.approx(0.9) and top.min_correlation == pytest.approx(0.9)
    assert {p.symbol: p.cluster for p in r.positions} == {"A": 1, "B": 1, "C": 2, "D": 2}
    # Cross correlation 0.2 < 0.5: the related grouping is the same here.
    assert [c.members for c in r.related_groups] == [["A", "B"], ["C", "D"]]
    # Heatmap: dendrogram order, exact correlations.
    m = r.correlation
    assert set(m.symbols) == set(w) and m.estimated == []
    i, j = m.symbols.index("A"), m.symbols.index("C")
    assert m.matrix[i][j] == pytest.approx(0.2)
    assert m.matrix[i][i] == 1.0
    assert r.shrinkage == 0.0 and r.sample_rows == 252
    assert r.window_end == AS_OF and r.notes == []


def test_compute_risk_with_shrinkage_uses_the_shrunk_matrix():
    rets = _b2_returns()
    w = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    r = compute_risk(w, rets.drop(columns="SPY"), rets["SPY"], AS_OF)
    lw = ledoit_wolf(rets[["A", "B", "C", "D"]])
    cov = lw.covariance.to_numpy() * PPY
    wv = np.full(4, 0.25)
    assert r.volatility == pytest.approx(math.sqrt(wv @ cov @ wv), rel=1e-12)
    assert r.shrinkage == pytest.approx(lw.shrinkage)
    assert 0.0 < r.shrinkage < 1.0
    # Shrinkage keeps the variances.
    vols = {p.symbol: p.volatility for p in r.positions}
    assert vols["A"] == pytest.approx(0.30) and vols["C"] == pytest.approx(0.20)


def test_all_in_benchmark():
    rets = _b2_returns()
    r = compute_risk({"SPY": 1.0}, rets, rets["SPY"], AS_OF)
    assert r.beta == pytest.approx(1.0, abs=1e-12)
    assert r.diversification_ratio == pytest.approx(1.0, abs=1e-12)
    assert r.volatility == pytest.approx(r.benchmark_volatility, rel=1e-12)
    assert r.volatility == pytest.approx(0.16)
    assert r.clusters == [] and r.correlation.symbols == ["SPY"]
    assert r.positions[0].contribution_pct == pytest.approx(1.0)


def test_duplicate_asset_is_one_bet():
    rets = _b2_returns()
    rets["SPY2"] = rets["SPY"]
    w = {"SPY": 0.5, "SPY2": 0.5, "C": 0.2}
    r = compute_risk(w, rets, rets["SPY"], AS_OF, NO_SHRINK)
    assert r.clusters[0].members == ["SPY", "SPY2"]
    assert r.clusters[0].mean_correlation == pytest.approx(1.0)
    # Shrinkage pulls the pair's correlation toward the average, but it stays one bet.
    shrunk = compute_risk(w, rets, rets["SPY"], AS_OF)
    assert shrunk.clusters[0].members == ["SPY", "SPY2"]
    assert 0.9 < shrunk.clusters[0].mean_correlation < 1.0


def test_scaling_weights():
    rets = _b2_returns()
    w = {"A": 0.3, "C": 0.2, "D": 0.1}
    r1 = compute_risk(w, rets, rets["SPY"], AS_OF)
    r2 = compute_risk({k: 2 * v for k, v in w.items()}, rets, rets["SPY"], AS_OF)
    assert r2.volatility == pytest.approx(2 * r1.volatility)
    assert r2.beta == pytest.approx(2 * r1.beta)
    p1 = {p.symbol: p for p in r1.positions}
    for p in r2.positions:
        assert p.contribution == pytest.approx(2 * p1[p.symbol].contribution)
        assert p.contribution_pct == pytest.approx(p1[p.symbol].contribution_pct)


def test_short_position_is_a_hedge_not_one_bet():
    rets = _b2_returns()
    r = compute_risk({"A": 0.5, "B": -0.5}, rets, rets["SPY"], AS_OF, NO_SHRINK)
    # rho 0.9 between the assets, but the positions move against each other.
    assert r.clusters == [] and r.related_groups == []
    # var = 0.25*0.09*2 - 2*0.25*0.9*0.09 = 0.0045
    assert r.volatility == pytest.approx(math.sqrt(0.0045))
    assert r.beta == pytest.approx(0.0, abs=1e-12)
    assert r.diversification_ratio == pytest.approx(0.30 / math.sqrt(0.0045))
    m = r.correlation
    assert m.matrix[m.symbols.index("A")][m.symbols.index("B")] == pytest.approx(0.9)


def _with_short_history(rets: pd.DataFrame, n_obs: int, slope: float, resid_sd: float):
    """A series that exists only on the last ``n_obs`` rows and equals
    ``slope * SPY + e`` there, with ``e`` orthogonal to SPY and mean zero."""
    spy = rets["SPY"].to_numpy()[-n_obs:]
    e = _noise(n_obs, 1, phase=2.0)[:, 0]
    e = e - e.mean()
    sc = spy - spy.mean()
    e = e - (e @ sc) / (sc @ sc) * sc
    e = e / np.sqrt((e**2).mean()) * resid_sd
    col = np.full(len(rets), np.nan)
    col[-n_obs:] = slope * spy + e
    return col


def test_short_history_market_model():
    rets = _b2_returns()
    rets["NEW"] = _with_short_history(rets, 80, 1.5, 0.01)
    w = {"A": 0.5, "NEW": 0.2}
    r = compute_risk(w, rets, rets["SPY"], AS_OF, NO_SHRINK)
    _json_ok(r)
    new = next(p for p in r.positions if p.symbol == "NEW")
    assert (new.method, new.anchor, new.observations) == ("regression", "SPY", 80)
    assert new.anchor_beta == pytest.approx(1.5)
    assert new.beta == pytest.approx(1.5)
    assert new.residual_volatility == pytest.approx(0.01 * math.sqrt(PPY))
    # Var(NEW) = 1.5^2 * 0.16^2 + resid; Cov(NEW, A) = 1.5 * Cov(SPY, A).
    var_new = 2.25 * 0.16**2 + 0.01**2 * PPY
    assert new.volatility == pytest.approx(math.sqrt(var_new))
    cov_a_new = 1.5 * 0.6 * 0.30 * 0.16
    expected_var = 0.25 * 0.09 + 0.04 * var_new + 2 * 0.5 * 0.2 * cov_a_new
    assert r.volatility == pytest.approx(math.sqrt(expected_var))
    m = r.correlation
    assert m.estimated == ["NEW"]
    assert m.matrix[m.symbols.index("A")][m.symbols.index("NEW")] == pytest.approx(
        cov_a_new / (0.30 * math.sqrt(var_new))
    )
    assert r.beta == pytest.approx(0.5 * 1.125 + 0.2 * 1.5)
    (n,) = [n for n in r.notes if n.code == "regression"]
    assert n.symbols == ["NEW"] and n.weight == 0.2
    assert "NEW (20.0% of net liquidation) has 80 usable returns" in n.message


def test_short_history_with_proxy_and_without():
    rets = _b2_returns()
    rets["TINY"] = _with_short_history(rets, 30, 1.0, 0.0)
    rets["NOPE"] = _with_short_history(rets, 30, 1.0, 0.0)
    w = {"A": 0.4, "TINY": 0.1, "NOPE": 0.05, "GONE": 0.03, "LOST": 0.02}
    proxies = {"tiny": "c", "lost": "XYZ"}  # XYZ has no data
    r = compute_risk(w, rets, rets["SPY"], AS_OF, NO_SHRINK, proxies=proxies)
    _json_ok(r)
    tiny = next(p for p in r.positions if p.symbol == "TINY")
    assert (tiny.method, tiny.anchor, tiny.anchor_beta) == ("proxy", "C", 1.0)
    assert tiny.volatility == pytest.approx(0.20)  # C's volatility
    assert tiny.beta == pytest.approx(0.375)  # C's beta
    unevaluated = {u.symbol: (u.reason, u.weight, u.observations) for u in r.not_evaluated}
    assert unevaluated == {
        "NOPE": ("short_history", 0.05, 30),
        "GONE": ("no_history", 0.03, 0),
        "LOST": ("anchor_unavailable", 0.02, 0),
    }
    assert {p.symbol for p in r.positions} == {"A", "TINY"}
    assert r.gross_weight == pytest.approx(0.6)
    assert r.evaluated_gross_weight == pytest.approx(0.5)
    codes = {n.code: n for n in r.notes}
    assert codes["not_evaluated.short_history"].weight == 0.05
    assert "5.0%" in codes["not_evaluated.short_history"].message
    assert "XYZ" in codes["not_evaluated.anchor_unavailable"].message
    assert codes["proxy"].symbols == ["TINY"]
    # Correlation of TINY with C's stand-in: A-TINY equals A-C = 0.2.
    m = r.correlation
    assert m.matrix[m.symbols.index("A")][m.symbols.index("TINY")] == pytest.approx(0.2)


def test_sparse_history_goes_to_the_market_model():
    rets = _b2_returns()
    gappy = rets["B"].copy()
    gappy.iloc[[10, 50, 90, 130, 170, 210, 220, 230, 240, 250]] = np.nan  # 10 gaps
    rets["B"] = gappy
    params = RiskParams(returns=ReturnsParams(max_row_loss=0.03), shrinkage="none")
    r = compute_risk({"A": 0.3, "B": 0.3}, rets, rets["SPY"], AS_OF, params)
    b = next(p for p in r.positions if p.symbol == "B")
    assert b.method == "regression" and b.observations == 242
    (n,) = [n for n in r.notes if n.code == "sparse_history"]
    assert "gaps on 10 of 252 days" in n.message
    # With the default 10% allowance the same data stays in the sample matrix.
    r2 = compute_risk({"A": 0.3, "B": 0.3}, rets, rets["SPY"], AS_OF, NO_SHRINK)
    assert next(p for p in r2.positions if p.symbol == "B").method == "sample"
    assert r2.sample_rows == 242


def test_cash_like_and_flat_assets():
    rets = _b2_returns()
    rets["SGOV"] = 0.00018
    rets["BIL"] = 0.00017
    w = {"A": 0.4, "C": 0.3, "SGOV": 0.2, "BIL": 0.1}
    r = compute_risk(w, rets, rets["SPY"], AS_OF, cash_like=["bil"])
    d = _json_ok(r)
    sgov = next(p for p in r.positions if p.symbol == "SGOV")
    assert sgov.volatility == 0.0
    assert sgov.contribution == pytest.approx(0.0, abs=1e-15)
    assert sgov.beta == pytest.approx(0.0, abs=1e-12)
    assert sgov.cluster is None
    m = d["correlation"]
    i = m["symbols"].index("SGOV")
    assert m["matrix"][i][i] is None
    (n,) = [n for n in r.notes if n.code == "excluded_from_clusters"]
    assert n.symbols == ["BIL", "SGOV"] and n.weight == pytest.approx(0.3)
    # Kept in the covariance (zero rows), so the volatility is that of A and C
    # under the shrinkage estimated on all four.
    lw = ledoit_wolf(rets[["A", "BIL", "C", "SGOV"]]).covariance * PPY
    wv = np.array([0.4, 0.1, 0.3, 0.2])
    assert r.volatility == pytest.approx(math.sqrt(wv @ lw.to_numpy() @ wv), rel=1e-12)
    assert sum(p.contribution for p in r.positions) == pytest.approx(r.volatility, abs=1e-12)


def test_notes_in_chinese_and_stale_data():
    rets = _b2_returns()
    rets["NOPE"] = _with_short_history(rets, 20, 1.0, 0.0)
    r = compute_risk({"A": 0.5, "NOPE": 0.1}, rets, rets["SPY"], date(2026, 12, 31), lang="zh")
    codes = {n.code: n.message for n in r.notes}
    assert "风险数字不包括它" in codes["not_evaluated.short_history"]
    assert "2026-12-11" in codes["stale_prices"] and "20 天" in codes["stale_prices"]


def test_short_benchmark_disables_beta():
    rets = _b2_returns()
    bench = rets["SPY"].copy()
    bench.iloc[:200] = np.nan
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, bench, AS_OF)
    assert r.beta is None and r.benchmark_volatility is None
    assert all(p.beta is None for p in r.positions)
    assert any(n.code == "benchmark_short" for n in r.notes)
    assert r.volatility is not None  # the rest still works


def test_no_evaluable_positions():
    rets = _b2_returns()
    r = compute_risk({"GONE": 0.5}, rets, rets["SPY"], AS_OF)
    d = _json_ok(r)
    assert r.volatility is None and r.positions == []
    assert [n.code for n in r.notes] == ["not_evaluated.no_history", "no_positions"]
    assert d["not_evaluated"][0]["weight"] == 0.5


def test_input_validation():
    rets = _b2_returns()
    with pytest.raises(ValueError, match="duplicate weight"):
        compute_risk({"spy": 0.5, "SPY": 0.5}, rets, rets["SPY"], AS_OF)
    with pytest.raises(ValueError, match="not finite"):
        compute_risk({"A": float("nan")}, rets, rets["SPY"], AS_OF)
    with pytest.raises(ValueError, match="related_correlation"):
        compute_risk(
            {"A": 1.0},
            rets,
            rets["SPY"],
            AS_OF,
            RiskParams(cluster_correlation=0.5, related_correlation=0.7),
        )


# ---------------------------------------------------------------------------
# Edge cases: calendars, time zones, duplicates, stopped prices, FX


def test_benchmark_calendar_running_past_the_data_is_stale_not_a_gap():
    # The benchmark series carries 30 empty business days after the data ends
    # (a calendar extended to as_of). Those rows hold no prices: they must not
    # count as gaps (which pushed every asset out of the sample) and the run
    # must say the data is stale.
    rets = _b2_returns()
    tail = pd.Series(np.nan, index=pd.bdate_range(AS_OF, periods=31)[1:])
    bench = pd.concat([rets["SPY"], tail])
    as_of = date(2027, 1, 22)
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, bench, as_of, NO_SHRINK)
    assert r.not_evaluated == []
    assert r.window_end == AS_OF and r.sample_rows == 252
    assert r.volatility == pytest.approx(math.sqrt(0.25 * 0.09 + 0.25 * 0.04 + 0.5 * 0.2 * 0.06))
    (stale,) = [n for n in r.notes if n.code == "stale_prices"]
    assert "2026-12-11" in stale.message and "42 days" in stale.message


def test_timezone_aware_inputs():
    rets = _b2_returns()
    rets.index = rets.index.tz_localize("America/New_York")
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, rets["SPY"], AS_OF, NO_SHRINK)
    assert r.window_end == AS_OF and r.sample_rows == 252
    assert r.beta == pytest.approx(0.5 * 1.125 + 0.5 * 0.375)


def test_empty_benchmark_series():
    rets = _b2_returns()
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, pd.Series(dtype=float), AS_OF, NO_SHRINK)
    _json_ok(r)
    assert r.beta is None and r.benchmark_volatility is None
    assert [n.code for n in r.notes] == ["benchmark_short"]
    assert r.volatility == pytest.approx(math.sqrt(0.25 * 0.09 + 0.25 * 0.04 + 0.5 * 0.2 * 0.06))


def test_duplicate_benchmark_dates_are_rejected():
    rets = _b2_returns()
    bench = pd.concat([rets["SPY"], rets["SPY"].iloc[-1:]])
    with pytest.raises(ValueError, match="duplicate dates"):
        compute_risk({"A": 0.5}, rets, bench, AS_OF)


def test_position_whose_prices_stopped_is_flagged():
    # A's prices stop three weeks before the end of the data (delisting, ticker
    # change, broken feed). 15 gaps of 252 rows keep it in the sample matrix,
    # so nothing else would tell the user its numbers end early.
    rets = _b2_returns()
    rets.iloc[-15:, rets.columns.get_loc("A")] = np.nan
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, rets["SPY"], AS_OF, NO_SHRINK)
    a = next(p for p in r.positions if p.symbol == "A")
    assert a.method == "sample"
    (n,) = [n for n in r.notes if n.code == "stale_position"]
    assert n.symbols == ["A"] and n.weight == 0.5
    assert "2026-11-20" in n.message and "21 days" in n.message
    zh = compute_risk({"A": 0.5, "C": 0.5}, rets, rets["SPY"], AS_OF, NO_SHRINK, lang="zh")
    (n,) = [n for n in zh.notes if n.code == "stale_position"]
    assert "2026-11-20" in n.message and "21 天" in n.message
    # Within the allowance (5 calendar days) nothing is said.
    rets = _b2_returns()
    rets.iloc[-1:, rets.columns.get_loc("A")] = np.nan
    r = compute_risk({"A": 0.5, "C": 0.5}, rets, rets["SPY"], AS_OF, NO_SHRINK)
    assert not [n for n in r.notes if n.code == "stale_position"]


def _fx_world(n: int = 300):
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=n)
    i = np.arange(n, dtype=float)
    spy = 0.01 * np.sin(0.7 * i + 0.3)
    eur_fx = 0.006 * np.cos(1.3 * i + 0.1)  # EUR/USD daily moves
    local = 0.5 * spy + 0.004 * np.sin(2.1 * i)
    rets = pd.DataFrame({"SPY": spy, "EURS": local}, index=idx)
    levels = pd.Series(1.10 * np.cumprod(1 + eur_fx), index=idx)
    levels = pd.concat([pd.Series([1.10], index=[idx[0] - pd.Timedelta(days=3)]), levels])
    return rets, levels, eur_fx


def test_foreign_holding_is_converted_to_base_currency_returns():
    rets, levels, eur_fx = _fx_world()
    w = {"SPY": 0.6, "EURS": 0.2}
    rep = compute_risk(
        w, rets, rets["SPY"], AS_OF, currencies={"EURS": "EUR"}, fx_rates={"EUR": levels}
    )
    usd = (1 + rets["EURS"]) * (1 + pd.Series(eur_fx, index=rets.index)) - 1
    ref = compute_risk(w, rets.assign(EURS=usd), rets["SPY"], AS_OF)
    by = {p.symbol: p for p in rep.positions}
    assert by["EURS"].volatility == pytest.approx(
        {p.symbol: p for p in ref.positions}["EURS"].volatility
    )
    assert rep.volatility == pytest.approx(ref.volatility)
    (note,) = [n for n in rep.notes if n.code == "fx_converted"]
    assert note.symbols == ["EURS"] and note.weight == pytest.approx(0.2)


def test_foreign_holding_without_fx_history_is_labelled():
    rets, _, _ = _fx_world()
    rep = compute_risk(
        {"SPY": 0.6, "EURS": 0.2},
        rets,
        rets["SPY"],
        AS_OF,
        currencies={"EURS": "EUR", "SPY": "USD"},
    )
    (note,) = [n for n in rep.notes if n.code == "foreign_currency"]
    assert note.symbols == ["EURS"] and note.weight == pytest.approx(0.2)
    assert "EUR" in note.message and "USD" in note.message
    zh = compute_risk(
        {"SPY": 0.6, "EURS": 0.2}, rets, rets["SPY"], AS_OF, currencies={"EURS": "EUR"}, lang="zh"
    )
    assert "未换算" in next(n.message for n in zh.notes if n.code == "foreign_currency")
