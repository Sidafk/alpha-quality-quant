# Alpha Quality

A study of stock selection in India, on data that includes the companies that failed. **Verdict: not proven.** From
2020 to 2026, years kept out of every design choice, the final 20-stock strategy returned 28.6% a year after costs,
against 14.9% for the Nifty 500 with dividends. But it fails three of the four tests set in advance. Known factors
explain its return, mainly smaller companies and momentum. What it offers is exposure to those, not a new source of
return.

| Test set in advance, judged on 2020 to 2026 | Needed | Result | |
|---|---|---|---|
| Sharpe ratio above the Nifty 500 | above 0.59 | 0.97 | pass |
| Alpha over four known factors | t above 2 | 0.6% a year, t = 0.14 | **fail** |
| Same search on markets where nothing is predictable | p below 5% | 12% | **fail** |
| Deflated Sharpe ratio, counting all 148 tries | above 0.95 | 0.94 | **fail** |

| January 2020 to December 2026 | Return a year | Sharpe | Worst fall | Four-factor alpha (t) |
|---|---|---|---|---|
| Final strategy, after costs | 28.6% | 0.97 | −37% | 0.6% (0.14) |
| Transformer, after costs | 26.4% | 1.05 | −33% | 5.9% (1.61) |
| All 500 stocks, equal weight, before costs | 21.6% | 0.82 | −42% | −2.4% (−1.57) |
| Nifty 500 with dividends | 14.9% | 0.59 | −38% | −1.3% (−0.70) |

Alphas run to 30 September 2026, where the factor data ends.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/strategy-dark.svg">
  <img alt="Growth of Rs 1 in the strategy, the Nifty 500 and an equal-weight portfolio, 2011 to 2026" src="docs/charts/strategy-light.svg">
</picture>

Research code, not investment advice. All results are simulated and before income tax.

## What this project is

Alpha Quality started as a stock-ranking score for Indian midcaps: regression alpha divided by downside
residual volatility, two stocks, checked daily. The first backtest looked good, but it only knew companies that
still exist today. This repository rebuilds the test from the exchange's own daily files, finds out what the
score is really worth, and searches for a version that survives trading costs. The rules were
[written down and committed](docs/PROTOCOL.md) before any of these results was computed, with later changes listed
there. For the new strategy, the years 2020 to 2026 stayed locked until the design was final.

## 1. The original score: a real signal that cannot pay for its trading

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/original-dark.svg">
  <img alt="The original V8 strategy before and after trading costs, against the Nifty 500" src="docs/charts/original-light.svg">
</picture>

| July 2011 to December 2026 | Return a year | Sharpe | Worst fall |
|---|---|---|---|
| V8 before costs | 32.9% | 0.82 | −60% |
| V8 after costs | −4.3% | −0.14 | −79% |
| Nifty 500 with dividends | 13.0% | 0.45 | −38% |

V8 replaces its whole portfolio about 35 times a year, and that costs roughly a third of the portfolio every year.

**How much survivorship bias was in the old universe?** Take today's midcaps and hold all of them, equally
weighted, from 2011 to 2019: 17.3% a year. Do the same with the midcaps that could be known at the time: about 6% a
year. The difference is not skill; it comes from knowing which companies would grow.

## 2. A version that can be traded

The search covered 144 variants on 2011 to 2019 only: four signals, 20 to 50 holdings, three sell rules, two
rebalancing intervals, with and without volatility scaling. A variant was scored together with its neighbours, so
that a lone lucky peak could not win. The choice:

* **Signal:** residual momentum. Regress a year of daily returns on the Nifty 50, skip the latest month, and
  divide the alpha by the volatility of what the market does not explain.
* **Portfolio:** the 20 best of the 500 most traded stocks, checked every five sessions. A stock is sold only when
  it falls out of the top 60, which cuts turnover from 35 times a year to 2.4.

On the design years it returned 23.2% a year after costs (Sharpe 0.78) against 11.4% for the Nifty 500. Those are
the years it was chosen on, so that number proves nothing by itself.

## 3. Is it luck?

On the design years, no: none of 200 synthetic markets matched the real result (p = 0.005). On the holdout the
answer is less clear: 23 of 200 did (p = 0.12).

Two more warnings. The probability of backtest overfitting is 0.70, meaning that the best variant in one half of the
design years usually fell below the median in the other half. And in the holdout the chosen variant ranked 51st of
144. The family of signals holds up, since 129 of 144 variants had a higher Sharpe ratio than the Nifty 500, but choosing
between its members is mostly noise. Started on ten different dates, the chosen rule returned 28.5% to 32.1% a year.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/audit-dark.svg">
  <img alt="Results of the same search on 200 synthetic markets without predictability, with the real result marked" src="docs/charts/audit-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/variants-dark.svg">
  <img alt="Sharpe ratios of all 144 variants in the design years and in the holdout, by signal" src="docs/charts/variants-light.svg">
</picture>

## 4. Do neural networks help?

Somewhat, at small size. A ridge regression, a feed-forward network and a transformer that compares all stocks with
each other were refitted every January on past data. The transformer had the best Sharpe ratio of the three on 2015 to
2019 (0.63, against 0.58 and 0.44) and went to the holdout. There its Sharpe ratio was 1.05 and its alpha 5.9% a year,
with a t-statistic of 1.61, still short of 2. It also trades 9.5 times a year, so its advantage is gone by Rs 10 crore.

## 5. Size and costs

Holdout results by portfolio size, after costs:

| Portfolio | Final strategy | Sharpe | Transformer | Sharpe |
|---|---|---|---|---|
| Rs 1 crore | 28.6% | 0.97 | 26.4% | 1.05 |
| Rs 10 crore | 24.8% | 0.84 | 21.0% | 0.82 |
| Rs 100 crore | 18.9% | 0.64 | 8.8% | 0.27 |
| Rs 1,000 crore | 13.4% | 0.43 | −10.4% | −0.69 |
| Rs 1 crore, all costs doubled | 25.8% | 0.88 | 20.4% | 0.79 |

## How it is built

* **Data.** 4,213 daily NSE files since 2010, including 229 formerly liquid companies that no longer trade.
  Splits, bonuses, dividends, rights issues and spin-offs come from NSE's own notices, and the result is
  cross-checked against Yahoo: 0.09% of 325,752 stock-days differ by more than 1%.
* **Engine.** Strategies and markets are simulated together as one tensor program, on an NVIDIA or Intel GPU or a
  CPU. A laptop's integrated GPU runs more than 50 backtests of 15 years each per second, which makes it practical to
  repeat the whole search on 200 synthetic markets.
* **Trading rules.** Orders fill at the next day's average price. Stocks locked at a circuit limit cannot be traded.
  Costs include STT, stamp duty, exchange fees, GST, depository charges, spread and market impact.
* **Tests.** 99 in total: 64 for the library, including an end-to-end build of a small fake exchange that contains every
  data trap found, and 35 for the original tool.

Details and references: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Run it

```bash
pip install -e ".[test]" && pytest

python -m alphaquality.data.nse bhav    --start 2010-01-01      # about 4,200 daily files
python -m alphaquality.data.nse actions --start 2010-01-01 --step 4
python -m alphaquality.data.nse index   --start 2012-03-01
python -m alphaquality.data.panel                               # build the dataset, about a minute
python -m alphaquality.data.nse bhav    --special               # weekend sessions the build found missing
python -m alphaquality.data.nse index   --special
python -m alphaquality.data.panel

python research/run.py original         # then: search, learn, audit, rehearse, holdout
python research/charts.py
```

Two more files go into `data/raw/`: `iima_four_factor_daily.csv`, the daily four-factor file from the
[IIM Ahmedabad data library](https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/), and NSE's
[list of renamed companies](https://nsearchives.nseindia.com/content/equities/symbolchange.csv).

The `holdout` stage refuses to run twice. To repeat it, delete `results/holdout.json` and commit first.

## What is where

| Folder | Contents |
|---|---|
| `alphaquality/` | Data builder, signals, costs, engine, learned models, statistics |
| `research/` | The staged runner, data checks and charts |
| `docs/` | Protocol with deviations, methodology, charts |
| `results/` | Every number quoted here, as JSON |
| `original/` | The original scanner, portfolio tracker and backtests, with bug fixes |

## Limits

* Today's cost rates are applied to every year, and income tax is left out. Short-term gains tax would take a
  sizeable part of the return of any strategy that trades this often.
* Market impact is a formula, not a record of real fills.
* One market and one 15-year history. The holdout years were kind to small companies: holding all 500 stocks equally
  returned 21.6% a year.
* The holdout is used up. Any change made after seeing it needs new data to be judged.
