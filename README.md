# Alpha Quality

A study of stock selection in India, on data that includes the companies that failed. The first strategy (round 1
below) was not proven. A second one (round 2), built from published research to fix the weaknesses of the first, was tested
once on January 1997 to June 2011, years no design choice had seen. **It passed all four tests set in advance, but still
fell 65% between January 2008 and March 2009.**

| Test set in advance, judged on 1997 to 2011 | Needed | Result | |
|---|---|---|---|
| Sharpe ratio above the market | above 0.48 | 0.92 | pass |
| Alpha over four known factors | t above 2 | 8.5% a year, t = 3.5 | pass |
| Same strategy on markets where nothing is predictable | p below 5% | 0.5% | pass |
| Deflated Sharpe ratio, counting all 158 tries | above 0.95 | 0.98 | pass |

| January 1997 to June 2011 | Return a year | Sharpe | Worst fall | Four-factor alpha (t) |
|---|---|---|---|---|
| Round 2 strategy, after costs | 27.1% | 0.92 | −65% | 8.5% (3.49) |
| The same with 25% in gold | 25.6% | 1.08 | −46% | 8.9% (4.26) |
| Round 1 strategy, after costs | 22.9% | 0.61 | −85% | 4.8% (1.00) |
| All eligible stocks, equal weight, before costs | 16.7% | 0.46 | −75% | −0.3% (−0.14) |
| Indian market with dividends | 16.9% | 0.48 | −69% | |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/exam-dark.svg">
  <img alt="Growth of Rs 1 in the round 2 strategy, the Indian market and all stocks, 1997 to 2011" src="docs/charts/exam-light.svg">
</picture>

Research code, not investment advice. All results are simulated, and before income tax unless stated.

## What this project is

Alpha Quality started as a stock-ranking score for Indian midcaps: regression alpha divided by downside
residual volatility, two stocks, checked daily. The first backtest looked good, but it only knew companies that
still exist today. This repository rebuilds the test from the exchange's own daily files, finds out what the
score is really worth, and searches for a version that survives trading costs. The rules were
[written down and committed](docs/PROTOCOL.md) before any of these results was computed, with later changes listed
there. In round 1 the years 2020 to 2026 stayed locked until the design was final, in round 2 the years 1997 to 2011.

## Old and new side by side

| | Round 1, 1997 to 2011 | Round 2, 1997 to 2011 | Round 1, 2011 to 2026 | Round 2, 2011 to 2026 | Round 1, last five years | Round 2, last five years |
|---|---|---|---|---|---|---|
| Return a year | 22.9% | 27.1% | 25.6% | 20.3% | 22.2% | 17.4% |
| Sharpe ratio | 0.61 | 0.92 | 0.87 | 0.89 | 0.74 | 0.72 |
| Sortino ratio | 0.84 | 1.28 | 1.17 | 1.18 | 0.99 | 0.95 |
| Worst fall | −85% | −65% | −40% | −32% | −35% | −23% |
| Volatility | 31% | 22% | 22% | 15% | 23% | 16% |
| Beta to the market | 0.98 | 0.73 | 1.02 | 0.83 | 1.26 | 1.03 |
| Four-factor alpha (t) | 4.8% (1.0) | 8.5% (3.5) | 4.8% (1.5) | 3.7% (2.5) | 2.1% (0.4) | 3.1% (1.3) |
| Information ratio | 0.37 | 0.61 | 0.80 | 0.83 | 0.75 | 0.87 |
| Trades that won | 49% | 51% | 53% | 54% | 50% | 44% |
| Average win / loss | +72% / −26% | +84% / −22% | +38% / −15% | +46% / −13% | +29% / −14% | +40% / −12% |
| Orders | 2,032 | 9,589 | 1,879 | 9,471 | 679 | 3,501 |
| Turnover a year | 1.9x | 1.1x | 2.2x | 1.2x | 2.5x | 1.4x |
| Trading costs a year | 12.3% | 2.5% | 2.6% | 0.6% | 1.3% | 0.5% |
| Capacity | Rs 5 lakh | Rs 24 lakh | Rs 2.2 crore | Rs 22 crore | Rs 20 crore | Rs 271 crore |

After costs, before tax, with Rs 1 crore. Turnover counts one side. Capacity is the largest account for which 95% of the orders
stay below a tenth of the stock's daily trading. The [full list](results/tearsheet.json) has more, such as rolling Sharpe
ratios, tail risk and Greeks.

* **1997 to 2011 is the fair comparison,** because neither strategy was designed on those years. There round 2 is ahead on
  every line that measures return or risk.
* **Round 1 earned more in the recent years,** with larger falls. Known factors explain its lead: its alpha is not
  significant in any period.
* **Neither has a significant alpha in the last five years.**
* The strategy only holds shares, so its option Greeks are zero. It behaves as if it had a little negative gamma: in the last
  five years it did about 1.9% worse than a straight line in a month when the market moved 10%.

## Round 2: seven weaknesses and what research says about them

The strategy holds 50 of the 500 most traded stocks. It averages four published signals: residual momentum, nearness to
the 52-week high, steady rather than jumpy gains, and low volatility. It buys the top tenth, sells below the top
fifth, and spreads its trades over four dates. On the years it was designed on, 2011 to 2026, it returned 20.3% a year
(Sharpe 0.89, worst fall −32%) against 13.0% for the Nifty 500. The rules, sources and everything tried are in the
[round 2 protocol](docs/PROTOCOL_ROUND2.md).

| Weakness of round 1 | Target for the exam | Exam result | |
|---|---|---|---|
| No edge beyond known factors, may be luck | the four tests above | all four | pass |
| Five stocks made 35% of the gain in 2020 to 2026 | below 20% | 13% | pass |
| One year made most of the lead | ahead of all stocks without its best year | 6.7 points a year | pass |
| Fell 40% between 2018 and 2020 | with gold, at most two thirds of the market's fall (−46.2%) | −46.4% | **missed** |
| Tax | after tax, ahead of an index fund's 15.9% | 24.6% | pass |
| Large accounts | with Rs 100 crore, Sharpe above 0.48 | 0.43 | **missed** |
| Small accounts | with Rs 1 lakh, flat fees below 1% a year | 1.8% | **missed** |

**How likely is overfitting?** Cut 2011 to 2026 into 16 blocks and pick the best backtest of all 154 rule-based tries on
any eight of them: on the other eight it lands in the worse half 35% of the time, where 50% would be a coin flip. The
round 2 strategy was not picked that way; its signals and portfolio rules were written down before the first backtest.
Held in every split, it lands in the worse half 18% of the time. On the unseen exam years its Sharpe ratio was 0.92,
against 0.89 on the design years.

**What this does not show.** Some of the papers behind the signals had already studied parts of 1997 to 2011, so these
years were new to this project but not to finance. Prices before 2002 come from a thin market with higher real costs;
with 0.5% brokerage on every trade the return is 25.6%. With
Rs 1 crore, 32% of the orders of 1997 to 2011 were larger than a tenth of the stock's daily trading and 5% larger than a
whole day's, which is hard to fill. With Rs 10 lakh 5.5% were above a tenth, and the return was 28.8%. In the 2009 rebound the strategy gained 68% and the market
94%. Volatility scaling and trend rules, the usual answers to crashes, did not pay for themselves on 2011 to 2026 and
were left out.

**Account size.** The backtest buys fractions of a share, which is not possible in India. Replayed over the last five years with
whole shares, real prices and flat fees, the strategy needs about Rs 5 lakh (17.8% a year, flat fees 0.7%). The
same rules traded once a month instead of on four dates need about Rs 1 lakh (18.5%, flat fees 0.8%). With
Rs 25,000 flat fees take 6% a year, with Rs 10,000 17%. A share that costs more than one and a half times the money set
aside for it is passed over for the next one on the list. Over the longer periods the once-a-month version returns
26.9% to 27.4% (1997 to 2011) and 19.4% to 21.5% (2011 to 2026), depending on the starting day.

## Stress tests

Thirteen tests change one thing at a time, 94 backtests in all. The rule was fixed before they ran: the Sharpe ratio has
to stay above the market's in every variant and in both periods. **All thirteen hold.** The table shows the worst variant of
each test, as return a year and Sharpe ratio.

| What was changed | 1997 to 2011: worst case | 2011 to 2026: worst case |
|---|---|---|
| Nothing: the strategy as frozen | 27.1%, 0.92 | 20.4%, 0.89 |
| Number of stocks, 30 to 100 | 100 stocks: 26.3%, 0.85 | 100 stocks: 20.5%, 0.89 |
| When to sell, below rank 60 to 200 | below rank 200: 26.0%, 0.87 | below rank 60: 21.0%, 0.93 |
| How often to trade, every 8 to 60 sessions | every 40 sessions: 26.3%, 0.88 | every 8 sessions: 20.4%, 0.89 |
| Look-back of 6, 9 or 15 months | 6 months: 22.0%, 0.74 | 6 months: 19.7%, 0.87 |
| One of the four signals left out | without residual momentum: 24.2%, 0.85 | without residual momentum: 17.3%, 0.76 |
| Trading 1 to 10 days late | 10 more days late: 25.8%, 0.87 | 10 more days late: 20.0%, 0.87 |
| Other starting days | 3 days later: 27.1%, 0.92 | 3 days later: 20.4%, 0.90 |
| Costs up to three times as high | triple: 22.2%, 0.74 | 0.5% brokerage: 18.7%, 0.80 |
| Only the 200 or 300 most traded stocks | top 200: 28.6%, 0.87 | top 200: 18.4%, 0.75 |
| A random half of all stocks, ten draws | draw 4: 21.4%, 0.69 | draw 2: 18.9%, 0.80 |
| Random errors in the prices the signals see | 2.0% a day: 26.4%, 0.88 | 1.0% a day: 19.6%, 0.85 |
| Stocks that stop trading lose 99%, not 30% | 99% lost instead of 30%: 23.8%, 0.79 | 99% lost instead of 30%: 19.4%, 0.83 |
| Without its ten best stocks | known only in hindsight: 24.1%, 0.81 | known only in hindsight: 18.1%, 0.77 |
| *Indian market, for comparison* | *16.9%, 0.48* | *13.0%, 0.45* |

The tests also show where the strategy is weak:

* Its lead has been shrinking. In the three thirds of 2011 to 2026 the Sharpe ratio was 1.10, 0.96 and 0.68.
* In the market's falls of 2021 to 2022 and 2024 to 2025 it lost 22% each time, the market 18%.
* In 10,000 simulated five-year futures it trails the market in 3% to 8% of cases. If the years look like 1997 to 2011
  again, it falls by half at some point in 24% of them.

The tests ran on an NVIDIA T4, where the unchanged strategy returns 20.4% instead of 20.3% for 2011 to 2026 (see Limits). They
follow the checklist of Arnott, Harvey and Markowitz (2019). One item on it cannot be tested here: how the
strategy does with real orders.

## Is it luck? 10,000 random stock pickers

Each random picker follows every rule of round 2, trades as much and pays the same costs, but draws its ranking by lot. The
pass mark was fixed before the run: fewer than 5% may reach the strategy's Sharpe ratio, in both periods. **Passed: none of
the 10,000 does, in either period.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/montecarlo-dark.svg">
  <img alt="Sharpe ratios of 10,000 random stock pickers in three periods, with the strategy marked" src="docs/charts/montecarlo-light.svg">
</picture>

| Sharpe ratio | Strategy | Middle picker | Best picker | Pickers as good as the strategy |
|---|---|---|---|---|
| 1997 to 2011 | 0.92 | 0.39 | 0.72 | 0 |
| 2011 to 2026 | 0.89 | 0.39 | 0.65 | 0 |
| Last five years | 0.71 | 0.57 | 0.97 | 1,187 (12%) |

The years 1997 to 2011 count for more, because the strategy was designed on the others. **In the last five years alone luck
cannot be ruled out:** one picker in eight did as well.

## Would the transformer have been the better choice?

The transformer from round 1 replaces its portfolio seven to ten times a year, the round 2 strategy about once. It was run
once, settings unchanged, on January 2000 to June 2011, years it had never seen. Four conditions for calling its heavy
trading worthwhile were set in advance. **It met none of them.**

| January 2000 to June 2011 | Transformer | Round 2 strategy | Market |
|---|---|---|---|
| Return a year before costs | 28.2% | 24.5% | 13.9% |
| **After costs** | **10.0%** | **21.3%** | |
| After costs and tax | 8.6% | 18.3% | 12.9% |
| After double costs | 0.8% | 18.7% | |
| Sharpe after costs | 0.26 | 0.74 | 0.39 |
| Worst fall | −73% | −65% | −69% |

Its forecasts were good: before costs it was ahead, with a four-factor alpha of 11.9% a year (t = 3.1). But trading took
about 18 points a year in a market that was still thin. With Rs 10 lakh instead of Rs 1 crore, where trades move prices less, it
returned 18.7% against 23.0%. From 2020 to 2026, when trading was cheaper, it kept up: 21.2% against 19.5% after costs and tax
(`results/transformer_2020_2026.json`).

## Round 1: the strategy tested on 2020 to 2026

**Verdict of round 1: not proven.** From 2020 to 2026, years kept out of every design choice, the final 20-stock strategy
returned 28.6% a year after costs, against 14.9% for the Nifty 500 with dividends. But it fails three of the four tests set in advance. Known factors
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

### The original score: a real signal that cannot pay for its trading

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

### A version that can be traded

The search covered 144 variants on 2011 to 2019 only: four signals, 20 to 50 holdings, three sell rules, two
rebalancing intervals, with and without volatility scaling. A variant was scored together with its neighbours, so
that a lone lucky peak could not win. The choice:

* **Signal:** residual momentum. Regress a year of daily returns on the Nifty 50, skip the latest month, and
  divide the alpha by the volatility of what the market does not explain.
* **Portfolio:** the 20 best of the 500 most traded stocks, checked every five sessions. A stock is sold only when
  it falls out of the top 60, which cuts turnover from 35 times a year to 2.4.

On the design years it returned 23.2% a year after costs (Sharpe 0.78) against 11.4% for the Nifty 500. Those are
the years it was chosen on, so that number proves nothing by itself.

### Was round 1 luck?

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

### Do neural networks help?

Somewhat, at small size. A ridge regression, a feed-forward network and a transformer that compares all stocks with
each other were refitted every January on past data. The transformer had the best Sharpe ratio of the three on 2015 to
2019 (0.63, against 0.58 and 0.44) and went to the holdout. There its Sharpe ratio was 1.05 and its alpha 5.9% a year,
with a t-statistic of 1.61, still short of 2. It also trades 9.5 times a year, so its advantage is gone by Rs 10 crore.

### Size and costs

Holdout results by portfolio size, after costs:

| Portfolio | Final strategy | Sharpe | Transformer | Sharpe |
|---|---|---|---|---|
| Rs 1 crore | 28.6% | 0.97 | 26.4% | 1.05 |
| Rs 10 crore | 24.8% | 0.84 | 21.0% | 0.82 |
| Rs 100 crore | 18.9% | 0.64 | 8.8% | 0.27 |
| Rs 1,000 crore | 13.4% | 0.43 | −10.4% | −0.69 |
| Rs 1 crore, all costs doubled | 25.8% | 0.88 | 20.4% | 0.79 |

## How it is built

* **Data.** Daily NSE files for 7,991 sessions from 1994 to 2026, including the companies that no longer trade: 229 formerly
  liquid ones since 2010 alone.
  Splits, bonuses, dividends, rights issues and spin-offs come from NSE's own notices, and the result is
  cross-checked against Yahoo: since 2010, 0.09% of 325,752 stock-days differ by more than 1%; before that, 0.6% of
  428,381 differ by more than 2%.
* **Engine.** Strategies and markets are simulated together as one tensor program, on an NVIDIA or Intel GPU or a
  CPU. A laptop's integrated GPU runs more than 50 backtests of 15 years each per second, which makes it practical to
  repeat the whole search on 200 synthetic markets. A free Colab T4 runs the 10,000 random pickers in about two minutes.
* **Trading rules.** Orders fill at the next day's average price. Stocks locked at a circuit limit cannot be traded.
  Costs include STT, stamp duty, exchange fees, GST, depository charges, spread and market impact.
* **Second simulator.** Plain Python that shares only the cost rates with the engine. It agrees with it and adds income tax, whole
  shares and a log of every order.
* **Tests.** 122 in total: 87 for the library, including an end-to-end build of a small fake exchange that contains every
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

Round 2 needs the older years as well, in their own folder:

```bash
python -m alphaquality.data.early copy      # daily files 1994 to 2009, from a public copy of NSE's archive
python -m alphaquality.data.early records   # splits, bonuses and dividends since 1994
python -m alphaquality.data.early build
python research/round2.py design            # then: ledger, rehearse, exam
python research/stress.py exam              # and: design
python research/transformer.py rehearse     # then: exam
python research/montecarlo.py exam          # and: design
python research/tearsheet.py                # old and new side by side
python research/accounts.py                 # small accounts, whole shares
```

The public copy lacks 44 of the days used here, 43 of them before 1997, so a rebuild can differ slightly.
The exam also reads two public series from `data/raw_early/`: the [monthly gold price](https://github.com/datasets/gold-prices)
as `gold_monthly.csv` and the [rupee rate](https://fred.stlouisfed.org/series/DEXINUS) as `usdinr.csv`.

## What is where

| Folder | Contents |
|---|---|
| `alphaquality/` | Data builders, signals, costs, engine, second simulator with tax, learned models, statistics |
| `research/` | Round 1 (`run.py`), round 2 (`round2.py`), stress tests, Monte Carlo, statistics, account sizes, the transformer test, data checks and charts |
| `docs/` | The rules of both rounds with every deviation, methodology, charts |
| `results/` | Every number quoted here, as JSON |
| `original/` | The original scanner, portfolio tracker and backtests, with bug fixes |

## Limits

* Today's cost and tax rates are applied to every year.
* Market impact is a formula, not a record of real fills.
* One market. The strategy has never traded with real money.
* The holdout years were kind to small companies: holding all 500 stocks equally returned 21.6% a year.
* Results depend a little on the computer. Many stocks tie on the share of rising days, and a CPU puts equal scores in a
  different order than a GPU. For 1997 to 2011 a GPU gives 27.1% a year, a CPU 26.7%, and random orders 26.8% to 27.3%.
* The holdout and the exam years are used up. Any change made after seeing them needs new data to be judged.
