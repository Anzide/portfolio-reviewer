"""Covariance, clustering and risk decomposition.

Method (research ``analytics-method.md`` sections 2.2-2.5, 6, 7):

* **Covariance.** Daily simple returns over a 1-year window, Ledoit-Wolf
  shrinkage toward the constant-correlation target with the 1/T sample matrix,
  annualized with the number of periods per year (252 for daily).
* **Short histories.** Positions outside the core sample set are not put in the
  sample matrix. Each is tied to one *anchor* series that is in it:

  - with at least ``min_obs_regression`` returns: ``r = a + b * anchor + e``,
    estimated on its own history; the anchor is the user's proxy for the
    symbol if it has enough history, otherwise the benchmark;
  - with fewer returns and a proxy: the proxy's returns stand in for it
    (``b = 1``, no residual);
  - otherwise it is left out of the risk numbers and listed with its weight.

  The anchor joins the shrinkage sample, and the position covariance is
  ``A S_anchor A' + diag(residual variances)``, which is positive
  semi-definite by construction. This is a one-factor version of the
  research's factor-model fill-in; its cross-covariance with other positions
  uses the anchor's sample covariance rather than factor betas of the core
  assets.
* **Decomposition.** ``sigma_p = sqrt(w' S w)``, marginal ``(S w)_i / sigma_p``,
  component ``w_i (S w)_i / sigma_p`` (sums to ``sigma_p``), percentage
  ``component / sigma_p`` (sums to 1; negative for hedges).
* **Beta.** Sample ``Cov(r_i, r_b) / Var(r_b)`` over the window; ``beta_p =
  sum w_i beta_i``.
* **Diversification ratio.** ``sum |w_i| sigma_i / sigma_p``; for a long-only
  book this is the usual ``w' sigma / sigma_p``, and with the absolute value it
  stays >= 1 when the book holds shorts.
* **Clusters.** Distance ``sqrt((1 - rho) / 2)`` (Lopez de Prado scaling; the
  thresholds below are only valid for this exact form), average linkage, cut
  at ``sqrt((1 - rho*) / 2)``. Correlations are signed by position direction
  (a short position's return is minus the asset's), so a long and a short in
  two correlated assets are a hedge, not one bet. Cash-like symbols and assets
  with annual volatility below ``min_cluster_volatility`` are left out.

Weights are exposures divided by net liquidation, keyed by market symbol;
options are already delta-mapped onto their underlying by the caller.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from ..i18n import Text, fmt_pct, tr
from ..models import Model
from .returns import ReturnsParams, date_index, select_window, to_base_currency

# A daily standard deviation below this is treated as exactly zero variance.
ZERO_STD = 1e-10
# Portfolio volatility below this is treated as zero (decomposition undefined).
ZERO_VOL = 1e-12
# A correlation exactly at the threshold counts as "at least this correlated".
_CUT_EPS = 1e-12

ShrinkageTarget = Literal["constant_correlation", "identity"]
EstimationMethod = Literal["sample", "regression", "proxy"]
UnevaluatedReason = Literal["no_history", "short_history", "anchor_unavailable"]


# ---------------------------------------------------------------------------
# Messages


MESSAGES: dict[str, Text] = {
    "fx_converted": {
        "en": "{symbols} ({weight} of net liquidation) are priced in {currencies}; their returns "
        "were converted to {base} with daily exchange rates.",
        "zh": "{symbols}（占净清算价值 {weight}）以 {currencies} 计价；其收益率已按每日汇率"
        "换算为 {base}。",
    },
    "foreign_currency": {
        "en": "{symbols} ({weight} of net liquidation) are priced in {currencies} and no "
        "exchange-rate history was available: their returns are in that currency, not "
        "converted to {base}, so volatility, beta and risk shares leave out currency moves.",
        "zh": "{symbols}（占净清算价值 {weight}）以 {currencies} 计价，且没有汇率历史："
        "其收益率按该货币计算，未换算为 {base}，因此波动率、beta 和风险贡献不包括汇率变动。",
    },
    "regression": {
        "en": "{symbol} ({weight} of net liquidation) has {obs} usable returns in the "
        "window, fewer than the {min_obs} needed for the sample matrix; its risk is "
        "estimated from its beta to {anchor}.",
        "zh": "{symbol}（占净清算价值 {weight}）在窗口内只有 {obs} 个可用收益率，"
        "少于样本矩阵所需的 {min_obs} 个；其风险按它对 {anchor} 的 beta 估算。",
    },
    "sparse_history": {
        "en": "{symbol} ({weight} of net liquidation) has gaps on {gaps} of {rows} days "
        "in the window, too many to keep it in the sample matrix; its risk is "
        "estimated from its beta to {anchor}.",
        "zh": "{symbol}（占净清算价值 {weight}）在窗口内的 {rows} 天中有 {gaps} 天缺少价格，"
        "缺口太多，不能放进样本矩阵；其风险按它对 {anchor} 的 beta 估算。",
    },
    "proxy": {
        "en": "{symbol} ({weight} of net liquidation) has only {obs} usable returns; "
        "{proxy} stands in for it in the risk numbers (beta 1, no risk of its own).",
        "zh": "{symbol}（占净清算价值 {weight}）只有 {obs} 个可用收益率；"
        "风险计算中用 {proxy} 代替它（beta 取 1，不计自身特有风险）。",
    },
    "proxy_unavailable": {
        "en": "The proxy {proxy} set for {symbol} has too little history in the window; "
        "{benchmark} is used instead.",
        "zh": "为 {symbol} 指定的替代序列 {proxy} 在窗口内历史太短，改用 {benchmark}。",
    },
    "not_evaluated.no_history": {
        "en": "{symbol} ({weight} of net liquidation) has no usable price history in the "
        "window and no proxy; it is left out of the risk numbers.",
        "zh": "{symbol}（占净清算价值 {weight}）在窗口内没有可用的价格历史，也没有指定替代序列；"
        "风险数字不包括它。",
    },
    "not_evaluated.short_history": {
        "en": "{symbol} ({weight} of net liquidation) has only {obs} usable returns "
        "(at least {min_reg} are needed for a beta) and no proxy; it is left out of the "
        "risk numbers.",
        "zh": "{symbol}（占净清算价值 {weight}）只有 {obs} 个可用收益率"
        "（估算 beta 至少需要 {min_reg} 个），也没有指定替代序列；风险数字不包括它。",
    },
    "not_evaluated.anchor_unavailable": {
        "en": "{symbol} ({weight} of net liquidation) has {obs} usable returns, too few "
        "for the sample matrix, and the series that would stand in for it ({anchor}) "
        "has too little history as well; it is left out of the risk numbers.",
        "zh": "{symbol}（占净清算价值 {weight}）只有 {obs} 个可用收益率，不足以放进样本矩阵，"
        "用来代替它的序列（{anchor}）历史也不够；风险数字不包括它。",
    },
    "benchmark_short": {
        "en": "The benchmark {benchmark} has only {obs} returns in the window "
        "(at least {min_obs} are needed); beta is not computed.",
        "zh": "基准 {benchmark} 在窗口内只有 {obs} 个收益率（至少需要 {min_obs} 个），"
        "因此不计算 beta。",
    },
    "beta_incomplete": {
        "en": "Beta to {benchmark} could not be computed for {symbols} ({weight} of net "
        "liquidation); the portfolio beta is not shown.",
        "zh": "{symbols}（占净清算价值 {weight}）对 {benchmark} 的 beta 无法计算，"
        "因此不显示组合 beta。",
    },
    "stale_prices": {
        "en": "The latest return in the data is from {last}, {days} days before {as_of}.",
        "zh": "数据中最新的收益率日期是 {last}，比 {as_of} 早 {days} 天。",
    },
    "stale_position": {
        "en": "The latest return of {symbol} ({weight} of net liquidation) is from {last}, "
        "{days} days before the rest of the data; its risk numbers end there.",
        "zh": "{symbol}（占净清算价值 {weight}）最新的收益率日期是 {last}，"
        "比其他数据早 {days} 天；它的风险数字只反映到这一天。",
    },
    "short_sample": {
        "en": "Only {rows} complete days are in the sample matrix (fewer than {min_obs}); "
        "the risk estimates are less reliable.",
        "zh": "样本矩阵只有 {rows} 个完整交易日（少于 {min_obs} 个），风险估计的可靠性较低。",
    },
    "matrix_repaired": {
        "en": "The covariance matrix had negative eigenvalues (smallest {eig}) and was "
        "repaired by clipping them at zero.",
        "zh": "协方差矩阵出现负特征值（最小为 {eig}），已将其截断为零后重建。",
    },
    "excluded_from_clusters": {
        "en": "{symbols} ({weight} of net liquidation) are cash-like or have annual "
        "volatility below {vol}; they are left out of the correlation clusters.",
        "zh": "{symbols}（占净清算价值 {weight}）属于类现金资产或年化波动率低于 {vol}，"
        "不参与相关性聚类。",
    },
    "no_positions": {
        "en": "No position could be evaluated, so there are no risk numbers.",
        "zh": "没有可以评估的持仓，因此没有风险数字。",
    },
    "zero_volatility": {
        "en": "The evaluated positions did not move in the window; volatility is zero and "
        "risk contributions are not defined.",
        "zh": "被评估的持仓在窗口内没有波动；波动率为零，风险贡献无意义。",
    },
}


# ---------------------------------------------------------------------------
# Result models


class RiskParams(Model):
    """Parameters of :func:`compute_risk`. Defaults follow the research; the
    thresholds are judgment calls, not standards."""

    returns: ReturnsParams = Field(default_factory=ReturnsParams)
    benchmark: str = "SPY"
    # A non-core position needs this many returns for its own beta to an anchor.
    min_obs_regression: int = 60
    # "none" uses the plain 1/T sample covariance (for checks and comparisons).
    shrinkage: Literal["constant_correlation", "none"] = "constant_correlation"
    cluster_correlation: float = 0.70  # "effectively one bet"
    related_correlation: float = 0.50  # looser "related" grouping
    min_cluster_volatility: float = 0.02  # annual; quieter assets are not clustered


class RiskNote(Model):
    """A data-quality or method note. ``weight`` is the signed share of net
    liquidation the note is about (``None`` when it concerns the whole run)."""

    code: str
    symbols: list[str] = Field(default_factory=list)
    weight: float | None = None
    message: str


class PositionRisk(Model):
    symbol: str
    weight: float  # signed exposure / net liquidation
    volatility: float | None  # annualized, of the asset (not weighted)
    beta: float | None  # to the benchmark
    marginal_contribution: float | None  # d sigma_p / d w_i
    contribution: float | None  # w_i * marginal; sums to sigma_p
    contribution_pct: float | None  # contribution / sigma_p; sums to 1
    observations: int  # usable returns of the symbol itself in the window
    method: EstimationMethod
    anchor: str | None = None  # series the risk was estimated from, if not "sample"
    anchor_beta: float | None = None  # slope on the anchor ("regression" / "proxy")
    residual_volatility: float | None = None  # annualized, "regression" only
    cluster: int | None = None  # id in ``RiskReport.clusters``
    related_group: int | None = None  # id in ``RiskReport.related_groups``


class Cluster(Model):
    id: int
    members: list[str]
    weight: float  # sum of signed weights
    gross_weight: float  # sum of absolute weights
    contribution: float | None  # sum of component contributions
    risk_share: float | None  # sum of percentage contributions
    mean_correlation: float  # average pairwise correlation, signed by position direction
    min_correlation: float


class CorrelationMatrix(Model):
    """Asset correlations of the evaluated positions, for a heatmap. Rows follow
    the clustering's dendrogram order, then the unclustered symbols. ``None`` =
    undefined (an asset with zero variance). Correlations are of the assets;
    clustering additionally flips the sign for short positions."""

    symbols: list[str]
    matrix: list[list[float | None]]
    estimated: list[str]  # symbols whose correlations come from an anchor model


class UnevaluatedPosition(Model):
    symbol: str
    weight: float
    observations: int
    reason: UnevaluatedReason
    anchor: str | None = None  # stand-in series that lacked history ("anchor_unavailable")


class RiskReport(Model):
    as_of: date
    benchmark: str
    window_start: date | None
    window_end: date | None
    sample_rows: int  # complete rows in the shrinkage sample
    periods_per_year: int
    volatility: float | None  # annualized portfolio volatility, fraction of net liquidation
    typical_monthly_move: float | None  # volatility / sqrt(12)
    beta: float | None
    benchmark_volatility: float | None
    diversification_ratio: float | None
    shrinkage: float | None  # Ledoit-Wolf intensity (0 when shrinkage is off)
    mean_correlation: float | None  # r-bar of the shrinkage sample
    gross_weight: float  # sum |w| of all positions passed in
    evaluated_gross_weight: float  # sum |w| of the positions in the risk numbers
    cluster_correlation: float
    related_correlation: float
    positions: list[PositionRisk]
    clusters: list[Cluster]  # groups of >= 2 at ``cluster_correlation``, by risk share
    related_groups: list[Cluster]  # groups of >= 2 at ``related_correlation``
    correlation: CorrelationMatrix
    not_evaluated: list[UnevaluatedPosition]
    notes: list[RiskNote]


class RiskDecomposition(Model):
    volatility: float
    marginal: dict[str, float | None]
    contribution: dict[str, float | None]
    contribution_pct: dict[str, float | None]
    diversification_ratio: float | None


# ---------------------------------------------------------------------------
# Ledoit-Wolf


@dataclass(frozen=True)
class ShrinkageResult:
    """Per-period (not annualized) covariance estimate."""

    covariance: pd.DataFrame  # delta * F + (1 - delta) * S
    sample: pd.DataFrame  # S with the 1/T convention
    target: pd.DataFrame  # F
    shrinkage: float  # delta in [0, 1]
    mean_correlation: float | None  # r-bar (constant-correlation target only)
    observations: int


def _as_matrix(returns: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, list[str]]:
    if isinstance(returns, pd.DataFrame):
        labels = [str(c) for c in returns.columns]
        x = returns.to_numpy(dtype="float64")
    else:
        x = np.asarray(returns, dtype="float64")
        if x.ndim != 2:
            raise ValueError("returns must be two-dimensional (T x N)")
        labels = [str(i) for i in range(x.shape[1])]
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("need at least 2 observations of at least 1 asset")
    if not np.isfinite(x).all():
        raise ValueError("returns contain NaN or infinite values; drop incomplete rows first")
    return x, labels


def sample_covariance(returns: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """1/T sample covariance of complete rows (the convention used throughout)."""
    x, labels = _as_matrix(returns)
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / x.shape[0]
    return pd.DataFrame((s + s.T) / 2, index=labels, columns=labels)


def ledoit_wolf(
    returns: pd.DataFrame | np.ndarray,
    target: ShrinkageTarget = "constant_correlation",
) -> ShrinkageResult:
    """Ledoit-Wolf shrinkage of the 1/T sample covariance.

    ``constant_correlation`` (default, Ledoit and Wolf 2003/2004): target with the
    sample variances on the diagonal and the average sample correlation off it.
    Matches PyPortfolioOpt's ``ledoit_wolf(shrinkage_target="constant_correlation")``
    when its sample matrix uses 1/T. ``identity``: scaled identity target
    (``trace(S)/N * I``), equal to ``sklearn.covariance.ledoit_wolf``.

    Columns with zero variance are kept (their rows are zero); they are left out
    of the average correlation. ``returns`` must have no missing values.
    """
    if target not in ("constant_correlation", "identity"):
        raise ValueError(f"unknown shrinkage target {target!r}")
    x, labels = _as_matrix(returns)
    t, n = x.shape
    xc = x - x.mean(axis=0)
    std0 = np.sqrt((xc**2).mean(axis=0))
    xc[:, std0 <= ZERO_STD] = 0.0
    s = xc.T @ xc / t
    s = (s + s.T) / 2
    var = np.diag(s).copy()
    sd = np.sqrt(var)
    live = sd > 0
    off = ~np.eye(n, dtype=bool)

    y = xc**2
    pi_mat = y.T @ y / t - s**2
    pi_hat = float(pi_mat.sum())

    r_bar: float | None = None
    if target == "identity":
        mu = float(np.trace(s)) / n
        f = mu * np.eye(n)
        gamma = float(((s - f) ** 2).sum())
        numerator = pi_hat
    else:
        pair = off & np.outer(live, live)
        if pair.any():
            corr = np.zeros_like(s)
            corr[pair] = s[pair] / np.outer(sd, sd)[pair]
            r_bar = float(corr[pair].mean())
        else:
            r_bar = 0.0 if n == 1 else None
        rb = r_bar if r_bar is not None else 0.0
        f = rb * np.outer(sd, sd)
        np.fill_diagonal(f, var)
        theta = (xc**3).T @ xc / t - var[:, None] * s
        ratio = np.zeros_like(s)
        rows = off & live[:, None]
        ratio[rows] = (sd[None, :] / np.where(live, sd, 1.0)[:, None])[rows]
        rho_hat = float(np.trace(pi_mat)) + rb * float((ratio * theta).sum())
        gamma = float(((f - s) ** 2).sum())
        numerator = pi_hat - rho_hat

    # The sample matrix already equals the target (up to rounding): nothing to shrink.
    if not math.isfinite(gamma) or gamma <= (1e-12 * float(np.linalg.norm(s))) ** 2:
        delta = 0.0
    else:
        delta = min(max(numerator / gamma / t, 0.0), 1.0)
    shrunk = delta * f + (1.0 - delta) * s
    shrunk = (shrunk + shrunk.T) / 2

    def frame(m: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(m, index=labels, columns=labels)

    return ShrinkageResult(
        covariance=frame(shrunk),
        sample=frame(s),
        target=frame(f),
        shrinkage=delta,
        mean_correlation=r_bar,
        observations=t,
    )


# ---------------------------------------------------------------------------
# Correlation and clustering


def correlation_from_covariance(cov: pd.DataFrame) -> pd.DataFrame:
    """``cov_ij / sqrt(cov_ii cov_jj)``; rows and columns of zero-variance assets
    are ``NaN`` (undefined), the diagonal of the others is exactly 1."""
    c = cov.to_numpy(dtype="float64")
    sd = np.sqrt(np.clip(np.diag(c), 0.0, None))
    live = sd > ZERO_STD
    out = np.full_like(c, np.nan)
    both = np.outer(live, live)
    out[both] = c[both] / np.outer(sd, sd)[both]
    out = np.clip(out, -1.0, 1.0)
    idx = np.flatnonzero(live)
    out[idx, idx] = 1.0
    return pd.DataFrame(out, index=cov.index, columns=cov.columns)


def distance_threshold(min_correlation: float) -> float:
    """Cut height ``sqrt((1 - rho*) / 2)``: 0.7 -> 0.3873, 0.5 -> 0.5."""
    if not -1.0 <= min_correlation <= 1.0:
        raise ValueError("correlation threshold must be in [-1, 1]")
    return math.sqrt((1.0 - min_correlation) / 2.0)


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """``d_ij = sqrt((1 - rho_ij) / 2)`` in [0, 1]: rho 1 -> 0, rho -1 -> 1."""
    c = corr.to_numpy(dtype="float64")
    if not np.isfinite(c).all():
        raise ValueError("correlation matrix has undefined entries; drop zero-variance assets")
    d = np.sqrt(np.clip((1.0 - c) / 2.0, 0.0, 1.0))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=corr.index, columns=corr.columns)


@dataclass(frozen=True)
class Clustering:
    """Average-linkage tree over ``symbols`` (in the input order)."""

    symbols: list[str]
    linkage: np.ndarray  # scipy linkage matrix, shape (n - 1, 4)
    order: list[str]  # dendrogram leaf order (for heatmaps)

    def groups(self, min_correlation: float) -> list[list[str]]:
        """Flat clusters whose members are, on average linkage, at least
        ``min_correlation`` correlated. Every symbol is in exactly one group;
        members sorted, groups sorted by their first member."""
        if not self.symbols:
            return []
        if len(self.symbols) == 1:
            return [list(self.symbols)]
        labels = fcluster(
            self.linkage, t=distance_threshold(min_correlation) + _CUT_EPS, criterion="distance"
        )
        groups: dict[int, list[str]] = {}
        for sym, lab in zip(self.symbols, labels, strict=True):
            groups.setdefault(int(lab), []).append(sym)
        return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def hierarchical_clustering(corr: pd.DataFrame) -> Clustering:
    """Average (UPGMA) linkage on the correlation distance."""
    symbols = [str(s) for s in corr.index]
    if list(corr.columns.astype(str)) != symbols:
        raise ValueError("correlation matrix must have the same row and column labels")
    if len(symbols) < 2:
        return Clustering(symbols=symbols, linkage=np.empty((0, 4)), order=symbols)
    d = correlation_distance(corr).to_numpy()
    z = linkage(squareform(d, checks=False), method="average")
    order = [symbols[i] for i in leaves_list(z)]
    return Clustering(symbols=symbols, linkage=z, order=order)


# ---------------------------------------------------------------------------
# Decomposition


def risk_decomposition(
    weights: Mapping[str, float] | pd.Series, cov: pd.DataFrame
) -> RiskDecomposition:
    """Euler decomposition of portfolio volatility for an (annualized)
    covariance matrix. Every weight key must be in ``cov``; symbols of ``cov``
    without a weight count as zero."""
    w_series = pd.Series(weights, dtype="float64")
    missing = sorted(set(w_series.index) - set(cov.index))
    if missing:
        raise ValueError(f"no covariance for {', '.join(map(str, missing))}")
    symbols = [str(s) for s in cov.index]
    w = w_series.reindex(cov.index).fillna(0.0).to_numpy()
    c = cov.to_numpy(dtype="float64")
    sw = c @ w
    var_p = float(w @ sw)
    vol = math.sqrt(max(var_p, 0.0))
    if vol <= ZERO_VOL:
        none: dict[str, float | None] = dict.fromkeys(symbols)
        return RiskDecomposition(
            volatility=vol,
            marginal=none,
            contribution=dict(none),
            contribution_pct=dict(none),
            diversification_ratio=None,
        )
    marginal = sw / vol
    contribution = w * marginal
    asset_vol = np.sqrt(np.clip(np.diag(c), 0.0, None))
    return RiskDecomposition(
        volatility=vol,
        marginal={s: float(v) for s, v in zip(symbols, marginal, strict=True)},
        contribution={s: float(v) for s, v in zip(symbols, contribution, strict=True)},
        contribution_pct={s: float(v / vol) for s, v in zip(symbols, contribution, strict=True)},
        diversification_ratio=float(np.abs(w) @ asset_vol / vol),
    )


def beta(asset: pd.Series, benchmark: pd.Series, min_obs: int = 2) -> float | None:
    """Sample ``Cov / Var`` over the dates where both have a return; ``None``
    with fewer than ``min_obs`` such dates or a flat benchmark."""
    both = pd.concat([asset, benchmark], axis=1, join="inner").dropna()
    if len(both) < max(min_obs, 2):
        return None
    a = both.iloc[:, 0].to_numpy()
    b = both.iloc[:, 1].to_numpy()
    bc = b - b.mean()
    var_b = float(bc @ bc)
    if math.sqrt(var_b / len(b)) <= ZERO_STD:
        return None
    return float((a - a.mean()) @ bc / var_b)


# ---------------------------------------------------------------------------
# compute_risk


@dataclass
class _Model:
    """How one evaluated position maps onto the sample universe."""

    method: EstimationMethod
    observations: int
    anchor: str | None = None
    slope: float = 1.0
    residual_var: float = 0.0  # annualized


def _regress(y: pd.Series, x: pd.Series, min_obs: int) -> tuple[float, float, int] | None:
    """OLS with intercept on common dates: (slope, residual variance 1/T, n)."""
    both = pd.concat([y, x], axis=1, join="inner").dropna()
    n = len(both)
    if n < max(min_obs, 2):
        return None
    yv = both.iloc[:, 0].to_numpy()
    xv = both.iloc[:, 1].to_numpy()
    xc = xv - xv.mean()
    sxx = float(xc @ xc)
    if math.sqrt(sxx / n) <= ZERO_STD:
        return None
    slope = float((yv - yv.mean()) @ xc / sxx)
    resid = yv - yv.mean() - slope * xc
    return slope, float(resid @ resid / n), n


def _row_loss(window: pd.DataFrame, cols: list[str]) -> float:
    if not len(window) or not cols:
        return 0.0
    return 1.0 - float(window[cols].notna().all(axis=1).sum()) / len(window)


def _cluster_stats(
    cid: int,
    members: list[str],
    weights: dict[str, float],
    signed_corr: pd.DataFrame,
    decomp: RiskDecomposition,
) -> Cluster:
    pairs = [float(signed_corr.at[a, b]) for i, a in enumerate(members) for b in members[i + 1 :]]
    contrib = [decomp.contribution[m] for m in members]
    pct = [decomp.contribution_pct[m] for m in members]
    return Cluster(
        id=cid,
        members=members,
        weight=sum(weights[m] for m in members),
        gross_weight=sum(abs(weights[m]) for m in members),
        contribution=None if any(v is None for v in contrib) else sum(contrib),  # type: ignore[misc]
        risk_share=None if any(v is None for v in pct) else sum(pct),  # type: ignore[misc]
        mean_correlation=sum(pairs) / len(pairs),
        min_correlation=min(pairs),
    )


def _rank_clusters(
    groups: list[list[str]],
    weights: dict[str, float],
    signed_corr: pd.DataFrame,
    decomp: RiskDecomposition,
) -> list[Cluster]:
    multi = [g for g in groups if len(g) >= 2]
    provisional = [_cluster_stats(0, g, weights, signed_corr, decomp) for g in multi]
    provisional.sort(
        key=lambda c: (
            -(c.risk_share if c.risk_share is not None else -math.inf),
            -c.gross_weight,
            c.members[0],
        )
    )
    return [c.model_copy(update={"id": i + 1}) for i, c in enumerate(provisional)]


def _clean(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def compute_risk(
    weights: Mapping[str, float],
    returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    as_of: date,
    params: RiskParams | None = None,
    *,
    proxies: Mapping[str, str] | None = None,
    cash_like: Iterable[str] = (),
    currencies: Mapping[str, str] | None = None,
    base_currency: str = "USD",
    fx_rates: Mapping[str, pd.Series] | None = None,
    lang: str = "en",
) -> RiskReport:
    """Portfolio risk report.

    ``weights``: signed exposure / net liquidation per market symbol (options
    already delta-mapped). ``returns``: wide frame of simple returns per period
    (from :func:`analytics.returns.simple_returns`; gaps as ``NaN``, any length).
    ``benchmark_returns``: the benchmark's returns on the same calendar; its
    dates are the calendar the window is counted on. ``proxies``: optional
    stand-in series per symbol (e.g. the sector ETF) for short histories; the
    proxy's returns must be columns of ``returns``. ``cash_like``: symbols kept
    in the covariance but left out of clustering. ``currencies``: the currency
    of each held symbol's price series; a series not in ``base_currency`` is
    turned into base-currency returns with ``fx_rates`` (see
    :func:`analytics.returns.to_base_currency`) and noted, or, without rates,
    kept in its own currency and noted as such. ``lang``: language of
    ``notes[].message``.
    """
    params = params or RiskParams()
    rp = params.returns
    if not (-1.0 <= params.related_correlation <= params.cluster_correlation <= 1.0):
        raise ValueError("need -1 <= related_correlation <= cluster_correlation <= 1")
    if params.min_obs_regression < 2:
        raise ValueError("min_obs_regression must be at least 2")
    bench_sym = params.benchmark.upper()
    notes: list[RiskNote] = []

    def note(code: str, symbols: list[str], share: float | None, /, **fields: object) -> None:
        notes.append(
            RiskNote(
                code=code,
                symbols=symbols,
                weight=share,
                message=tr(MESSAGES[code], lang, **fields),
            )
        )

    # -- inputs ------------------------------------------------------------
    w_all: dict[str, float] = {}
    for key, value in weights.items():
        sym = str(key).upper()
        if sym in w_all:
            raise ValueError(f"duplicate weight for {sym}")
        if not math.isfinite(float(value)):
            raise ValueError(f"weight for {sym} is not finite")
        if abs(float(value)) > 0.0:
            w_all[sym] = float(value)
    proxy_map = {str(k).upper(): str(v).upper() for k, v in (proxies or {}).items()}
    cash_set = {str(s).upper() for s in cash_like}

    rets = returns.copy()
    rets.index = date_index(returns.index, "returns")
    rets.columns = [str(c).upper() for c in rets.columns]
    if rets.columns.has_duplicates:
        raise ValueError("duplicate symbols in the returns frame")
    if currencies:
        held_ccy = {str(k).upper(): v for k, v in currencies.items() if str(k).upper() in w_all}
        fx = to_base_currency(rets, held_ccy, base_currency, fx_rates)
        rets = fx.returns
        for code, found in (("fx_converted", fx.converted), ("foreign_currency", fx.unconverted)):
            if found:
                syms = sorted(found)
                share = sum(abs(w_all[s]) for s in syms)
                note(
                    code,
                    syms,
                    share,
                    symbols=", ".join(syms),
                    weight=fmt_pct(share),
                    currencies=", ".join(sorted(set(found.values()))),
                    base=base_currency.upper(),
                )
    if rets.index.has_duplicates:
        raise ValueError("duplicate dates in the returns frame")
    bench = pd.Series(benchmark_returns, dtype="float64")
    if len(bench) == 0:
        bench = pd.Series([], index=pd.DatetimeIndex([]), dtype="float64")
    bench.index = date_index(bench.index, "benchmark_returns")
    if bench.index.has_duplicates:
        raise ValueError("duplicate dates in benchmark_returns")
    bench = bench.sort_index()
    calendar = bench.index if len(bench) else rets.index.sort_values()
    rets = rets.reindex(calendar)
    # The benchmark series is authoritative for the benchmark symbol.
    rets[bench_sym] = bench.reindex(calendar)

    held = sorted(w_all)
    held_cols = [s for s in held if s in rets.columns]
    needed = sorted(
        set(held_cols) | {p for p in proxy_map.values() if p in rets.columns} | {bench_sym}
    )
    # A calendar row on which none of the series has a return (e.g. a benchmark
    # calendar that runs past the end of the data) is not a trading day of this
    # data: dropped, so it neither counts as a gap nor hides stale data.
    rets = rets.loc[rets[needed].notna().any(axis=1)]
    panel = select_window(rets[held_cols], as_of, rp, calendar_symbol=bench_sym)
    window_full = select_window(rets[needed], as_of, rp, calendar_symbol=bench_sym).window_returns
    obs_all = window_full.notna().sum()
    n_rows = len(window_full)

    def obs_of(sym: str) -> int:
        return int(obs_all[sym]) if sym in obs_all.index else 0

    bench_win = window_full[bench_sym]
    bench_obs = obs_of(bench_sym)
    bench_ok = bench_obs >= rp.min_obs
    if not bench_ok:
        note(
            "benchmark_short",
            [bench_sym],
            None,
            benchmark=bench_sym,
            obs=bench_obs,
            min_obs=rp.min_obs,
        )

    if n_rows:
        last = window_full.index[-1].date()
        if (as_of - last).days > rp.max_staleness_days:
            note(
                "stale_prices",
                [],
                None,
                last=last.isoformat(),
                days=(as_of - last).days,
                as_of=as_of.isoformat(),
            )

    # A held series that ends well before the rest of the data (delisting,
    # ticker change, broken feed) is flagged even when it stays in the sample.
    for c in panel.coverage:
        if c.last_date is None or not n_rows:
            continue
        lag = (window_full.index[-1].date() - c.last_date).days
        if lag > rp.max_staleness_days:
            note(
                "stale_position",
                [c.symbol],
                w_all[c.symbol],
                symbol=c.symbol,
                weight=fmt_pct(w_all[c.symbol]),
                last=c.last_date.isoformat(),
                days=lag,
            )

    core = list(panel.core)

    def anchor_ok(sym: str) -> bool:
        if sym in core:
            return True
        if sym not in window_full.columns or obs_of(sym) < rp.min_obs:
            return False
        return _row_loss(window_full, core + [sym]) <= rp.max_row_loss + 1e-12

    # -- per-position estimation method ------------------------------------
    models: dict[str, _Model] = {}
    unevaluated: list[UnevaluatedPosition] = []
    pending_notes: list[tuple[str, str, dict[str, object]]] = []
    for sym in held:
        n_obs = obs_of(sym) if sym in held_cols else 0
        if sym in core:
            models[sym] = _Model(method="sample", observations=n_obs)
            continue
        proxy = proxy_map.get(sym)
        proxy_usable = proxy is not None and proxy != sym and anchor_ok(proxy)
        if n_obs >= params.min_obs_regression:
            anchor: str | None = None
            if proxy_usable:
                anchor = proxy
            elif bench_ok and anchor_ok(bench_sym):
                anchor = bench_sym
                if proxy is not None and proxy != sym:
                    pending_notes.append(
                        ("proxy_unavailable", sym, {"proxy": proxy, "benchmark": bench_sym})
                    )
            fit = (
                _regress(window_full[sym], window_full[anchor], params.min_obs_regression)
                if anchor
                else None
            )
            if anchor and fit:
                slope, resid_var, _ = fit
                models[sym] = _Model(
                    method="regression",
                    observations=n_obs,
                    anchor=anchor,
                    slope=slope,
                    residual_var=resid_var * rp.periods_per_year,
                )
                status = panel.status(sym)
                if status == "sparse":
                    gaps = n_rows - n_obs
                    pending_notes.append(
                        ("sparse_history", sym, {"gaps": gaps, "rows": n_rows, "anchor": anchor})
                    )
                else:
                    pending_notes.append(
                        ("regression", sym, {"obs": n_obs, "min_obs": rp.min_obs, "anchor": anchor})
                    )
                continue
            unevaluated.append(
                UnevaluatedPosition(
                    symbol=sym,
                    weight=w_all[sym],
                    observations=n_obs,
                    reason="anchor_unavailable",
                    anchor=anchor or proxy or bench_sym,
                )
            )
            continue
        if proxy_usable:
            models[sym] = _Model(method="proxy", observations=n_obs, anchor=proxy)
            pending_notes.append(("proxy", sym, {"obs": n_obs, "proxy": proxy}))
            continue
        reason: UnevaluatedReason
        if proxy is not None and proxy != sym:
            reason = "anchor_unavailable"
        elif n_obs == 0:
            reason = "no_history"
        else:
            reason = "short_history"
        unevaluated.append(
            UnevaluatedPosition(
                symbol=sym,
                weight=w_all[sym],
                observations=n_obs,
                reason=reason,
                anchor=proxy if reason == "anchor_unavailable" else None,
            )
        )

    for code, sym, fields in pending_notes:
        note(code, [sym], w_all[sym], symbol=sym, weight=fmt_pct(w_all[sym]), **fields)
    for u in unevaluated:
        note(
            f"not_evaluated.{u.reason}",
            [u.symbol],
            u.weight,
            symbol=u.symbol,
            weight=fmt_pct(u.weight),
            obs=u.observations,
            min_reg=params.min_obs_regression,
            anchor=u.anchor or "",
        )

    evaluated = sorted(models)
    gross = sum(abs(v) for v in w_all.values())
    eval_gross = sum(abs(w_all[s]) for s in evaluated)
    win_start = window_full.index[0].date() if n_rows else None
    win_end = window_full.index[-1].date() if n_rows else None

    def empty_report(sample_rows: int = 0) -> RiskReport:
        return RiskReport(
            as_of=as_of,
            benchmark=bench_sym,
            window_start=win_start,
            window_end=win_end,
            sample_rows=sample_rows,
            periods_per_year=rp.periods_per_year,
            volatility=None,
            typical_monthly_move=None,
            beta=None,
            benchmark_volatility=None,
            diversification_ratio=None,
            shrinkage=None,
            mean_correlation=None,
            gross_weight=gross,
            evaluated_gross_weight=0.0,
            cluster_correlation=params.cluster_correlation,
            related_correlation=params.related_correlation,
            positions=[],
            clusters=[],
            related_groups=[],
            correlation=CorrelationMatrix(symbols=[], matrix=[], estimated=[]),
            not_evaluated=unevaluated,
            notes=notes,
        )

    if not evaluated:
        note("no_positions", [], None)
        return empty_report()

    # -- covariance on the sample universe -----------------------------------
    anchors = sorted({m.anchor for m in models.values() if m.anchor} - set(core))
    universe = sorted(set(core) | set(anchors))
    sample = window_full.loc[window_full[universe].notna().all(axis=1), universe]
    sample_rows = len(sample)
    if sample_rows < 2:
        # Cannot happen when every universe member has >= min_obs returns and
        # the row-loss rule holds; guarded so a bad parameter set fails loudly.
        raise ValueError("fewer than 2 complete rows in the sample; check the window parameters")
    if sample_rows < rp.min_obs:
        note("short_sample", [], None, rows=sample_rows, min_obs=rp.min_obs)
    if params.shrinkage == "constant_correlation":
        lw = ledoit_wolf(sample, "constant_correlation")
        cov_u = lw.covariance
        delta: float | None = lw.shrinkage
        r_bar = lw.mean_correlation
    else:
        cov_u = sample_covariance(sample)
        delta = 0.0
        r_bar = ledoit_wolf(sample, "constant_correlation").mean_correlation
    cov_u = cov_u * rp.periods_per_year

    a = np.zeros((len(evaluated), len(universe)))
    resid = np.zeros(len(evaluated))
    col = {s: j for j, s in enumerate(universe)}
    for i, sym in enumerate(evaluated):
        m = models[sym]
        if m.method == "sample":
            a[i, col[sym]] = 1.0
        else:
            assert m.anchor is not None
            a[i, col[m.anchor]] = m.slope
            resid[i] = m.residual_var
    cov = a @ cov_u.to_numpy() @ a.T + np.diag(resid)
    cov = (cov + cov.T) / 2
    eig = np.linalg.eigvalsh(cov)
    if eig.min() < -1e-12 * max(float(np.trace(cov)), ZERO_STD):
        vals, vecs = np.linalg.eigh(cov)
        cov = vecs @ np.diag(np.clip(vals, 0.0, None)) @ vecs.T
        cov = (cov + cov.T) / 2
        note("matrix_repaired", [], None, eig=f"{eig.min():.3g}")
    cov_df = pd.DataFrame(cov, index=evaluated, columns=evaluated)

    # -- decomposition ------------------------------------------------------
    w_eval = {s: w_all[s] for s in evaluated}
    decomp = risk_decomposition(w_eval, cov_df)
    vol_p = decomp.volatility
    if vol_p <= ZERO_VOL:
        note("zero_volatility", [], None)

    # -- betas ----------------------------------------------------------------
    betas: dict[str, float | None] = {}
    bench_beta_cache: dict[str, float | None] = {}

    def sample_beta(sym: str) -> float | None:
        if sym not in bench_beta_cache:
            bench_beta_cache[sym] = (
                beta(window_full[sym], bench_win, params.min_obs_regression) if bench_ok else None
            )
        return bench_beta_cache[sym]

    for sym in evaluated:
        m = models[sym]
        if m.method == "sample":
            betas[sym] = sample_beta(sym)
        else:
            assert m.anchor is not None
            anchor_beta = 1.0 if m.anchor == bench_sym and bench_ok else sample_beta(m.anchor)
            betas[sym] = None if anchor_beta is None else m.slope * anchor_beta
    port_beta: float | None = None
    if bench_ok:
        missing_beta = [s for s in evaluated if betas[s] is None]
        if missing_beta:
            note(
                "beta_incomplete",
                missing_beta,
                sum(w_all[s] for s in missing_beta),
                symbols=", ".join(missing_beta),
                weight=fmt_pct(sum(w_all[s] for s in missing_beta)),
                benchmark=bench_sym,
            )
        else:
            port_beta = sum(w_all[s] * betas[s] for s in evaluated)  # type: ignore[operator]
    bench_vol: float | None = None
    if bench_ok:
        bv = bench_win.dropna().to_numpy()
        bench_vol = float(np.sqrt(((bv - bv.mean()) ** 2).mean() * rp.periods_per_year))

    # -- correlation and clusters ----------------------------------------------
    corr = correlation_from_covariance(cov_df)
    asset_vol = {s: math.sqrt(max(cov_df.at[s, s], 0.0)) for s in evaluated}
    clusterable = [
        s
        for s in evaluated
        if s not in cash_set
        and asset_vol[s] >= params.min_cluster_volatility
        and np.isfinite(corr.at[s, s])
    ]
    excluded = [s for s in evaluated if s not in clusterable]
    if excluded:
        note(
            "excluded_from_clusters",
            excluded,
            sum(w_all[s] for s in excluded),
            symbols=", ".join(excluded),
            weight=fmt_pct(sum(w_all[s] for s in excluded)),
            vol=fmt_pct(params.min_cluster_volatility),
        )
    sign = pd.Series({s: 1.0 if w_all[s] > 0 else -1.0 for s in clusterable})
    signed = corr.loc[clusterable, clusterable].mul(sign, axis=0).mul(sign, axis=1)
    tree = hierarchical_clustering(signed)
    clusters = _rank_clusters(tree.groups(params.cluster_correlation), w_all, signed, decomp)
    related = _rank_clusters(tree.groups(params.related_correlation), w_all, signed, decomp)
    cluster_of = {m: c.id for c in clusters for m in c.members}
    related_of = {m: c.id for c in related for m in c.members}

    order = tree.order + [s for s in evaluated if s not in tree.order]
    corr_ordered = corr.loc[order, order].to_numpy()
    matrix = [[_clean(v) for v in row] for row in corr_ordered]

    positions = [
        PositionRisk(
            symbol=s,
            weight=w_all[s],
            volatility=_clean(asset_vol[s]),
            beta=_clean(betas[s]),
            marginal_contribution=_clean(decomp.marginal[s]),
            contribution=_clean(decomp.contribution[s]),
            contribution_pct=_clean(decomp.contribution_pct[s]),
            observations=models[s].observations,
            method=models[s].method,
            anchor=models[s].anchor,
            anchor_beta=models[s].slope if models[s].method != "sample" else None,
            residual_volatility=(
                math.sqrt(models[s].residual_var) if models[s].method == "regression" else None
            ),
            cluster=cluster_of.get(s),
            related_group=related_of.get(s),
        )
        for s in evaluated
    ]
    positions.sort(
        key=lambda p: (-(p.contribution if p.contribution is not None else -math.inf), p.symbol)
    )

    return RiskReport(
        as_of=as_of,
        benchmark=bench_sym,
        window_start=win_start,
        window_end=win_end,
        sample_rows=sample_rows,
        periods_per_year=rp.periods_per_year,
        volatility=_clean(vol_p),
        typical_monthly_move=_clean(vol_p / math.sqrt(12.0)),
        beta=_clean(port_beta),
        benchmark_volatility=_clean(bench_vol),
        diversification_ratio=_clean(decomp.diversification_ratio),
        shrinkage=delta,
        mean_correlation=_clean(r_bar),
        gross_weight=gross,
        evaluated_gross_weight=eval_gross,
        cluster_correlation=params.cluster_correlation,
        related_correlation=params.related_correlation,
        positions=positions,
        clusters=clusters,
        related_groups=related,
        correlation=CorrelationMatrix(
            symbols=order,
            matrix=matrix,
            estimated=[s for s in order if models[s].method != "sample"],
        ),
        not_evaluated=unevaluated,
        notes=notes,
    )
