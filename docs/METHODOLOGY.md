# Methodology

Every number in a review is computed by code from the broker snapshot and the
stored market data. Agents may quote these numbers and must cite them; they
do not produce any. This page describes how each number is computed and
where it stops being reliable. The analytics are pure functions: they take an
explicit `as_of` date and never read the clock, the network or the database,
so a run can be reproduced from its inputs.

## 1. Conventions

- **Weights** are exposure divided by net liquidation, signed: a short
  position has a negative weight.
- **Returns** are simple daily returns of the split- and dividend-adjusted
  close, on the benchmark's trading calendar (SPY by default). Prices are
  never forward-filled: a missing price makes that day's and the next day's
  return missing, because a fill would invent a zero return followed by a
  catch-up return and pull correlations toward zero. Rows with a gap in any
  asset of the sample are dropped, never pairwise.
- **Annualization**: daily volatility times the square root of 252.
- **Data quality travels with the data.** Missing, partial, stale and
  estimated inputs are flagged, and every result says which share of the
  portfolio it could not evaluate. A section that cannot be computed is left
  out with the reason; the other sections still run.

## 2. Exposure and look-through

- **Per position.** Stocks, ETFs and funds count at market value in the base
  currency. Options count at delta-adjusted notional, quantity x multiplier x
  delta x spot, added to the underlying; the option's own market value stays
  in net liquidation but is not counted again. Futures count at notional.
  Broker cash counts at its base amount.
- **Option delta** is the Black-Scholes-Merton delta (section 6). Volatility
  is the implied volatility of the option's own mark, else of its quote in the
  option chain, else the underlying's one-year realized volatility (at least
  60 returns); spot comes from market data, else from a held position in the
  underlying. An option without spot or volatility is not
  evaluated: it is left out of every breakdown, and its market value as a
  share of net liquidation is reported.
- **Look-through.** A fund with known holdings is split into those holdings.
  Long weights that add up to more than one (N-PORT reports shares of net
  assets, so funds with liabilities exceed 100%) are scaled down and the raw
  sum is reported. The part of a fund its holdings list does not cover is
  "unattributed"; a fund without holdings is wholly unattributed. Leveraged
  and inverse funds are multiplied by their factor and not looked through.
  Derivative lines inside a fund go to "unclassified: derivatives", because
  their reported value is not their notional.
- **Breakdowns** by asset class, sector, industry, country and currency.
  "Does not apply" (sector for a bond fund) and "unknown" are kept apart; every
  breakdown has an "unclassified" bucket, even at zero.
- **Cash and cash-like.** Broker cash, money-market and T-bill funds and cash
  lines inside funds. They are left out of concentration.
- **Concentration** uses gross weights, so shorts count. At holding level,
  options are merged into their underlying and each fund is one line. At
  issuer level, look-through lines are merged by issuer (CIK, CUSIP issuer
  prefix, ISIN, ticker, then the normalised name), so GOOG and GOOGL are one
  issuer. Funds without holdings are left out of the issuer level and their
  weight is reported as excluded; with partly covered funds the issuer
  Herfindahl index is a lower bound. The effective number of names is one
  over the Herfindahl index: the number of equal positions that would be as
  concentrated.
- **Leverage** is gross exposure of all positions (options at delta-adjusted
  notional, cash-like funds included, broker cash excluded) over net
  liquidation.

Limits: N-PORT holdings are quarterly and one to three months old, and a
stale holdings list can misstate a single name by several percentage points;
the holdings date is shown with every look-through result. A holding inside
a fund takes its sector from the app's own classification when that symbol is
classified (for example because you also hold it), else from the holdings
source; holdings with neither are unclassified.

## 3. Risk: covariance, contributions and clusters

- **Covariance.** Daily returns over one year (252 returns), Ledoit-Wolf
  shrinkage toward a constant-correlation target, annualized.
- **Other currencies.** Returns of a holding priced in another currency than
  the base are turned into base-currency returns with daily FX reference
  rates (Frankfurter, else Yahoo), for the risk numbers here and the factor
  model of section 4. Without rates the series stays in its own currency and
  a note names it with its weight.
- **Short histories.** A position with too little history for the sample is
  tied to one anchor series: with at least 60 returns, a regression on its
  proxy ETF (its sector or industry fund, as in section 4) or else the
  benchmark; with fewer returns, the proxy stands in for it; without a proxy
  it is left out of the risk numbers and listed with its weight.
- **Decomposition.** Portfolio volatility `sqrt(w' S w)`; each position's
  component `w_i (S w)_i / sigma_p` (the components sum to the portfolio
  volatility) and its percentage share (negative for a hedge).
- **Typical one-month move**: annual volatility over `sqrt(12)`, shown as a
  share of net liquidation and in money. If returns were normal, about two
  months in three would stay within it.
- **Beta** to the benchmark, from the sample covariance over the window;
  portfolio beta is the weighted sum.
- **Diversification ratio**: the sum of `|w_i| sigma_i` over portfolio
  volatility.
- **Clusters** ("effectively one bet"). Distance `sqrt((1 - rho) / 2)`,
  average linkage, cut at a correlation of `review.cluster_correlation`
  (default 0.70). Correlations are signed by position direction, so a long
  and a short in two correlated assets are a hedge, not a cluster. Cash-like
  assets and assets with annual volatility below 2% are left out.
- **Related positions.** The same tree cut at a correlation of 0.50 (or at
  the cluster threshold, if that is set lower) gives looser groups. The Risk page shows them in a second table, "Related
  positions", below the clusters; a group with the same members as a cluster
  is not repeated there.

Limits: one year of daily returns describes the recent regime only;
correlations rise in sell-offs, so clusters and diversification look better in
calm years than in a crash. Broker cash is left out of the weights before the
risk and factor numbers are computed, so cash in a currency other than the
base currency adds no currency risk to them (it does appear in the currency
breakdown of section 2).

## 4. Factor model

- **Factors.** Five ETF proxies: US equity market (SPY), rates (IEF), US dollar
  (UUP, which follows the EUR-heavy DXY), gold (GLD) and oil futures (USO,
  front-month futures that can drift far from spot oil). Each position also
  gets one sector or industry ETF (SOXX for semiconductors, the SPDR sector
  funds otherwise); broad index funds get none.
- **Regression.** Ordinary least squares with an intercept over the last 504
  daily returns. 126 rows or more give a full-confidence result; 60 to 125
  rows are flagged low confidence; fewer rows map the position onto a proxy
  ETF with beta 1. Standard errors are Newey-West (lag 5 for 504 rows); a beta
  with |t| of 2 or more is marked significant.
- **Reported**: betas with t-statistics, R-squared, residual volatility and
  the window. The intercept ("alpha") is estimated but never reported.
- **Collinearity.** The variance inflation factor of every factor is reported.
  When the market and the sector factor are highly collinear, their sum is
  reliable and the split between them is not.
- **Portfolio exposures** are weighted sums of position betas. These are
  multiple-regression betas: the SPY exposure here is not the one-factor beta
  of section 3.
- **Factor covariance** for scenarios uses ten years (2,520 rows, at least 750).

Limits: betas are unstable over time. Every figure carries its window, and
scenario results built on them assume today's betas hold.

## 5. Scenarios

All scenarios apply a move to today's holdings at once: no rebalancing, no
time decay.

**Hypothetical factor shocks**: US stocks -20%, 10-year yield +100bp, dollar
+10%, gold -15%, semiconductors -30%, oil futures +30%, and stagflation (US
stocks -15%, 10-year yield +100bp, oil futures +30%). Each runs in two modes:

- *consistent* (the headline): the factors not shocked move by their
  conditional expectation given the shocked ones, under the ten-year factor
  covariance; the implied moves are shown with the result;
- *isolated*: only the shocked factors move.

A position moves by the sum of its betas times the factor moves. A yield
change becomes an IEF return through IEF's empirical 10-year duration (6.79),
with a convexity term for large moves.

**Historical replays** over fixed close-to-close windows: the 2007-2009
financial crisis (whole, the Lehman phase and the final leg), the 2011 US
downgrade, the 2013 taper tantrum, the 2015 China devaluation, the
2015-2016 oil and China sell-off, the February 2018 volatility spike, the
fourth quarter of 2018, the 2020 Covid crash, the 2022 rate rise, the 2023
regional bank failures, the 2024 carry-trade unwind and the October-November
2026 decline. Each position uses, in order: its own prices over the window; a
designated predecessor (for example BIL for SGOV); or its factor model with
today's betas, with a band of plus or minus one residual standard deviation.
The modelled share of the result is reported; when more than half of the
absolute profit and loss is modelled, no total is given.

**Options are always repriced in full** with Black-Scholes-Merton, never by
delta. The underlying moves by its scenario return and volatility is scaled
by a multiplier: for hypothetical shocks 1 + 2.5 x the market drop (so -20%
gives x1.5), for replays the ratio of VIX at the end and start of the window,
in both cases between x0.5 and x3. One multiplier applies to all strikes (no
skew).

Limits: instantaneous moves overstate losses that would unfold over months
and understate path effects; history does not repeat with today's holdings;
a scenario says nothing about how likely it is. Historical replays apply
past moves to today's holdings; they are not backtests. The factor model is
linear, while real crashes are not and correlations rise towards 1 in a
crisis. The consistent mode assumes normally distributed factor moves; real
extremes are larger and more frequent. The Risk page's headline "worst
scenario" is the lowest computed result among the consistent shocks and the
replays that give a total.

## 6. Option pricing

European Black-Scholes-Merton with a continuous dividend yield, used for
deltas, scenario repricing and hedge costs. Listed US equity options are
American: for calls on non-dividend payers the European value is exact,
otherwise it is a lower bound, close except for deep in-the-money puts and
calls just before an ex-dividend date. Puts with more than half a year left
or in the money are flagged in scenarios for that reason. The risk-free rate
is the 3-month T-bill yield from FRED.

Free option data is thin. Yahoo is the only free chain, and its quotes are
often stale or wide off-hours and for illiquid contracts. For hedge costs the
app recomputes implied volatility from the mid of bid and ask and never uses
the provider's implied-volatility field. A quote is not used when the bid is
zero, the spread is wider than 10% of the mid (for mids under $1, wider than
10 cents), open interest is under 500 (or under 10 per contract needed), the
quote is more than two sessions old, or the mid gives no implied volatility
between 1% and 500%. When no usable quote is
left, the result says so instead of showing a price.

## 7. Hedge selection

Hedge suggestions are computed by code; the hedge agent only explains them and
may add no hedge of its own. The pipeline:

1. **Qualify a target.** Targets are single long holdings, groups (your
   correlation clusters, and held names with an R-squared of at least 0.40 to
   a sector or theme fund) and the whole risky book. A target qualifies when a
   trigger fires (single-name weight 20%, group weight 35%, risk share 35% for
   a name or 50% for a group, a loss of 10% of net liquidation in any
   scenario, portfolio beta to SPY above 1.3) and the gates pass (hedging
   enabled, fresh data, a hedge of at least $5,000, hysteresis and a
   20-session cool-down so a suggestion does not flicker). At most three
   targets are worked out.
2. **Select the instrument.** For each candidate fund (SPY and QQQ always):
   minimum-variance beta, R-squared, out-of-sample hedge effectiveness (beta
   fitted on the year before the test year, evaluated on the last year),
   tracking error, a one-sigma basis band in money, the range of the rolling
   63-day beta, dollar volume and contract fit. Funds are ranked by
   out-of-sample effectiveness, which must reach
   `hedging.min_hedge_effectiveness` (default 30%). Leveraged and inverse
   funds are never the instrument.
3. **Size.** Hedge notional is beta times the target's value. Shares are
   rounded down; contracts are notional-matched. If the rounded coverage
   misses by more than `hedging.sizing_tolerance` (default 25%), the next fund
   with a smaller contract is tried. No size above 1 + the tolerance of the
   computed hedge is shown.
4. **Price the alternatives** in one table: no hedge, trim, short the fund
   (only with `allow_short_etf`), inverse funds (comparison rows only, with
   their decay), a put, a put spread, a collar and covered calls on held names
   (options only with `allow_options`). Each row has executable prices (ask to
   buy, bid to sell), cost today and over the horizon, carry per year, maximum
   loss, protection range, capital needed, liquidity checks, scenario results
   at expiry and tax flags. Rows whose yearly carry exceeds
   `hedging.max_cost_pct_nav_per_year` (default 2% of net liquidation) are
   marked over budget.
5. **Freeze a claim.** Every alternative, the no-hedge baseline included,
   records its inputs, a condition (for example "the underlying closes at or
   below 90% of today's close before the horizon ends") and a verification
   condition that the scoring job checks later.

Refusals enforced in code: no order tickets, no naked short options, no
predictions, leveraged and inverse funds only as comparison rows, and tax
consequences only as flags to discuss with a tax professional.

Limits: hedge analysis is in USD only; positions priced in other currencies
are left out of the targets, and accounts in other base currencies get no
suggestions. Scored claims test the market condition, not whether the hedge
was worth its cost.

## 8. Account housekeeping and rule checks

About 40 deterministic checks read the snapshot, trade history, cash
transactions, events and the other facts. Each states the exact numbers its
text uses, so the evidence validator can find them, and a check that cannot
decide reports "not evaluated" with the reason instead of staying silent.

| Family | Checks |
|---|---|
| Options | expirations, in or near the money into expiry, automatic exercise surprise, early assignment before an ex-dividend date, pin risk, post-expiry margin, deep in-the-money short options, adjusted non-standard options |
| Tax (US taxable accounts) | wash sale triggered, possible, window still open, recent purchase, short sale; lot about to turn long-term; holding period affected by a hedge; qualified-dividend holding period |
| Dividends | upcoming ex-dates and pay dates, accrual not paid, payment in lieu, withholding rate |
| Margin | margin cushion, leverage, negative SMA, look-ahead margin deficit, day-trading status |
| Cash | idle cash, borrowing while holding cash-like assets, margin loan, trading on unsettled cash in a cash account, negative cash in an IRA or cash account |
| Concentration | single name, cluster, tiny leftover positions, positions without a thesis, stale thesis |
| Corporate actions | pending action on a holding, symbol no longer listed or halted, splits, special dividend on the underlying of a held option (OCC may adjust the option) |

The tax checks run only when `tax.profile` is `us_taxable` (`off` hides them).

**The tax-advice boundary.** Tax checks state dates, amounts, the rule and its
consequence, list their assumptions, and end with "This is an automated
reading of IRS rules, not tax advice. Confirm with a tax professional before
acting." They never say which trade to make or rank actions by after-tax
outcome. Wash-sale matching follows IRS Publication 550 (replacement shares
matched in purchase order, each absorbing one loss, option contracts counted
as contracts x multiplier shares, long puts never a replacement). The app sees
one account, so every wash-sale statement is a lower bound: purchases in
other accounts, a spouse's accounts, IRAs and dividend reinvestment count too,
and a "safe date" is never a guarantee. All dates are trade dates in US
Eastern time.

**Margin.** The Flex Web Service has no margin requirement, excess liquidity
or SMA. Margin checks that need those numbers report "not evaluated"; they
never estimate a number the broker did not supply.

**Account type.** Whether the account is a cash or a margin account, and
whether it is an IRA, comes from the Account Information section of the Flex
statement: Account Capabilities says cash or margin, and Customer Type or
Account Type says whether it is an IRA (IB Entity and Customer Type are kept
as IBKR wrote them). Where the broker
data leaves it unknown (CSV files, or a Flex query without those fields), the
settings `account.capability` and `account.is_ira` fill it in; a value the
broker reports always wins. `tax.profile = "us_ira"` also makes the account
count as an IRA, whatever the other two say.

These checks depend on the account type:

- trading on unsettled cash in a cash account, and negative cash in an IRA or
  cash account: both report "not evaluated" while cash or margin is unknown
  (the second not when the account is known to be an IRA);
- margin loan (an IRA or a cash account cannot borrow);
- post-expiry margin (in an IRA or a cash account, cash must pay for the
  shares delivered);
- in or near the money into expiry (in a cash account, settled cash stands in
  for the available funds the broker did not report);
- negative SMA and day-trading status (neither applies to a cash account);
- payment in lieu of dividends (not in an IRA).

While cash or margin is unknown, the checks after the first item treat the
account as a margin account.

**Rule alerts beyond housekeeping** (no model needed): a thesis whose
quantitative condition triggered; high and critical events about a held
name; issuers whose weight including fund look-through reaches
`review.single_name_watch`; clusters whose share of portfolio risk reaches
`review.cluster_risk_share_warning`; the worst consistent or historical
scenario losing at least 10% of net liquidation; and each active hedge
suggestion. All thresholds are judgment calls, not standards, and most are
settings.

Severity levels: critical (money or tax treatment is likely lost within about
a trading day unless you act), warning, watch, info.

## 9. Theses

A thesis records why you hold a position and how you would know it is wrong.
Quantitative conditions are checked by code on every run:

| Metric | Computed as |
|---|---|
| `price` | last split-adjusted close (the broker's mark if stored prices are old) |
| `drawdown_from_cost` | last price / average cost - 1 |
| `drawdown_from_high` | total-return drawdown from the high since the thesis start |
| `weight` | the symbol's share of net liquidation (delta-adjusted when exposure is available) |
| `relative_return_since_start` | the symbol's total return minus the benchmark's since the start |

A condition is triggered, OK or unknown. The rules verdict is broken if any
condition is triggered, unknown if any is unknown or none is quantitative,
weakened if any is close to its threshold, intact otherwise. Qualitative
conditions are left to the thesis agent.

## 10. Agents and evidence

Agents read a fact sheet: one line per value with a path such as
`portfolio.positions[NVDA].weight = 0.1834`. They cite those paths, document
URLs or event ids. Before anything is shown, the validator:

1. resolves every reference and replaces the quoted value with the real one; a
   draft with no resolvable evidence is rejected;
2. compares every number in the text with the numbers the agent was shown,
   within the rounding of the written number (18.3% matches 0.1834), and lists
   the ones it cannot find on the alert;
3. removes verification conditions that code could not score (unknown
   subject, horizon out of range, a percentage written as a whole number);
4. rejects hedge alerts that name an unknown instrument or use order-like or
   promotional wording.

The critic then keeps, downgrades or drops each draft, preferring a model from
another vendor; dropped drafts are kept, so the scorecard can show whether the
critic was right. A headline or summary with numbers that are not in the facts
is replaced by the one written by code.

## 11. Scoring of alerts

An alert with a verification condition is a dated claim:
`metric(subject[, benchmark]) comparator threshold` over a horizon in calendar
days from the run date. Today the hedge suggestions always carry one; agent
alerts carry one when their claim can be checked. Rule alerts that describe
the portfolio as it is (a concentration, a stress loss) carry none. The
condition is frozen when the alert is created. Scoring runs as the last stage of
every review, and on its own with `pfr score` or from the Jobs page.

- **Window.** From the first trading day on or after the start date to the
  last trading day on or before the due date. A window is complete only when
  the price series has a bar on or after the due date and no hole near either
  end; path measures also require no gap of more than five days inside.
- **Metrics**: total return; return relative to a benchmark; maximum drawdown;
  realized volatility; price level (the lowest or highest split-adjusted close
  in the window touches the level); and whether an event of a given type
  occurred (only events with a confirmed or occurred date count).
- **Portfolio claims** use the weights frozen at the start date, held without
  trading; later trades never change the score. These are the run's exposure
  weights (options delta-adjusted onto their underlying), the same the agents
  saw; the snapshot's market-value weights are used only when the run kept no
  exposure facts.
- **Outcomes**: hit when the condition held, miss when it did not,
  inconclusive when the data or the condition did not allow a judgment (the
  detail says why). Missing data is retried for seven days after the due
  date before it becomes inconclusive. Claims marked manual are left to you.

An alert that a later run replaces (the same issue raised again, or anything
reported earlier by the rule checks or by an agent that ran again) is marked
superseded instead of staying on the open list. It keeps its verification condition
and is scored like any other.

**The scorecard** groups outcomes by agent, kind and severity. Inconclusive
outcomes are shown but never enter a rate. Repeats of the same ongoing issue
with overlapping windows count once. Below 20 decided alerts a group shows
counts only, without a hit rate. The hit rate comes with a 90% Wilson
interval, and alerts that state a confidence get a Brier score and a
reliability table. The Brier score is the mean squared gap between the stated
confidence and the outcome (1 for a hit, 0 for a miss): lower is better, and
always saying 50% scores 0.25. The reliability table groups decided alerts by
stated confidence; an agent is well calibrated when each group's hit rate is
close to the confidence it stated. Alerts the critic dropped are counted
separately; they were never shown to you, and a high hit rate among them
would mean the critic drops good alerts. A short
calibration note from the scorecard is given to the agents and the critic in
the next review.
