# Research protocol

Written and committed before any point-in-time result was computed. The commit
date is the evidence. Anything done differently afterwards is listed under
"Deviations" at the bottom, with the reason.

## Question

The Alpha Quality score ranks stocks by regression alpha over downside residual
volatility. In the literature this is a short-horizon, downside-scaled form of
residual momentum (Blitz, Huij and Martens 2011). Does it predict returns in
Indian equities once survivorship bias, corporate actions, circuit limits and
trading costs are handled? And what is the best version that can be traded?

## Data

| Item | Rule |
|---|---|
| Prices | NSE daily bhavcopies from January 2010, all securities, including those later delisted |
| Corporate actions | NSE's own notices. Splits, bonuses and rights adjust prices; dividends are added to returns |
| Securities | Equity shares only (ISIN `INE...01`). ETFs, bonds, SME listings and DVRs are excluded |
| Factors | IIM Ahmedabad four-factor data for India, survivorship-adjusted series |

## Universe, decided using only past data

At each month-end, rank stocks by median daily traded value over the previous
126 sessions. A stock needs 252 sessions of history and a price of at least Rs 10.

* **Investable universe:** ranks 1 to 500.
* **Midcap band:** ranks 101 to 250. This is the point-in-time stand-in for the
  Nifty Midcap list that the original strategy used.

## Trading assumptions

* Signals use data up to the close of day t. Trades fill at the volume-weighted
  average price of day t+1.
* No buying a stock locked at its upper circuit, no selling one locked at its
  lower circuit. Stocks in trade-to-trade series can be sold but not bought.
* Costs: STT, exchange and SEBI fees, stamp duty and GST at statutory rates, a
  Rs 15.34 depository charge per stock sold, 5 bp half-spread, and square-root
  market impact (one daily volatility times the square root of participation).
* Portfolio size Rs 1 crore unless stated. Capacity is reported separately.
* A holding that stops trading for good is written off at 70% of its last price.
* Long only. An overnight short in the cash market is not possible in India.

## Samples

| Sample | Period | Use |
|---|---|---|
| Design | July 2011 to December 2019 | All choices are made here |
| Holdout | January 2020 to December 2026 | Evaluated once, after the design is frozen |

## Stage 1: the original strategy

V8 exactly as published (21-day regression, 48-day average, momentum gate at
-5%, top 2, checked daily) on the midcap band. No tuning.

## Stage 2: a rule-based version

144 variants on the design sample:

* Signal: V8 score; the same formula over 12 months skipping the last one;
  residual momentum 12-1; plain momentum 12-1
* Holdings: 20, 30 or 50
* Buy/hold band (Novy-Marx and Velikov 2016): sell when a stock falls below 1x,
  2x or 3x the number of holdings
* Rebalancing: every 5 or 21 sessions
* Volatility scaling (Barroso and Santa-Clara 2015): off, or on with exposure
  capped at 100%

**Selection rule.** Each variant is scored by the average net Sharpe ratio of
itself and its direct neighbours in the grid, not by its own result. V8 turned
out to be an isolated peak; this rule is there to avoid choosing another one.

## Stage 3: learned versions

Ridge regression, a feed-forward network and a transformer with attention across
stocks (after Kelly, Kuznetsov, Malamud and Xu 2025), all on the same
price-and-volume features. Models are refitted every year on past data only,
with a 21-session gap before each test year. Settings are fixed in advance and
not tuned. Portfolio construction is copied from the Stage 2 winner. The model
with the best net Sharpe over 2015 to 2019 goes to the holdout.

## Stage 4: can the process fool itself?

Following the falsification audit of Nikolopoulos (2026), the whole Stage 2
search is repeated on synthetic markets with no predictability. On random days
the sign of every stock's market-adjusted return is flipped. Volatility,
correlations, listings, liquidity and costs stay as they were; anything a signal
could learn is destroyed. The share of synthetic markets that match or beat the
real result is the p-value of the entire process, selection included.

## What would count as success

For the strategy to be called supported, all four must hold on the holdout:

1. Net Sharpe ratio above that of the Nifty 500 total-return index.
2. Four-factor alpha with a Newey-West t-statistic above 2.
3. Whole-process p-value below 5%.
4. Deflated Sharpe ratio above 0.95, counting every variant tried.

If any of these fails, the README says so in its first paragraph.

## Deviations

None so far.
