# Research protocol, round 2

Written on 25 December 2026, before any round 2 result was computed. Round 1
([PROTOCOL.md](PROTOCOL.md)) ended with a strategy that beat the market but failed three of
its four tests, and a closer look found seven weaknesses. Round 2 answers each one with a
published method and grades the result on years that no strategy in this project has touched.

## Samples

| Sample | Period | Use |
|---|---|---|
| Design | July 2011 to December 2026 | Already seen in round 1. Every choice is made here |
| Exam | January 1997 to June 2011 | Opened once, after the design is frozen |

Testing on years *before* the design sample follows Linnainmaa and Roberts (2018), who found that
most published anomalies disappear there. The exam holds the 2000 technology crash, the 2008
crisis and the rebound of 2009, the hardest episodes for momentum.

**Exam data.** NSE's daily files go back to November 1994. Notices of splits, bonuses and dividends
are nearly complete from 2005 and patchy before. Earlier splits and bonuses are detected from
overnight gaps that no price band allowed; missing dividends lower the return of every stock
portfolio alike, but not of the benchmark, which is the IIM Ahmedabad market return with dividends.
Data errors may be fixed by looking at single stock-days, never at strategy results.

## The seven weaknesses

| Weakness found in round 1 | Published answer | What is done |
|---|---|---|
| 1. No return beyond known factors | Residual momentum (Blitz, Huij and Martens 2011), nearness to the 52-week high (George and Hwang 2004), smooth rather than jumpy price paths (Da, Gurun and Warachka 2014), low volatility (Blitz and van Vliet 2007; in India Agarwalla, Jacob, Varma and Vasudevan 2014) | Average the four ranks |
| 2. Could be luck | Combining signals chosen by backtest is almost as biased as picking the best one (Novy-Marx 2015) | All four signals enter with equal weight; none is dropped or reweighted for its backtest. Unseen exam years |
| 3. A few stocks made most of the gain | Most wealth comes from few stocks, so own more of them (Bessembinder 2018) | 50 holdings, the best tenth, as in Blitz and van Vliet (2018) |
| 4. One year made most of the lead | Results depend on the rebalancing date (Hoffstein, Sibears and Faber 2019) | Four overlapping quarter-portfolios, each rebalanced every 20 sessions |
| 5. Sharp falls | Momentum crashes follow market declines and high volatility (Daniel and Moskowitz 2016); scale by volatility (Barroso and Santa-Clara 2015; Harvey et al. 2018) or follow the trend (Faber 2007; Moskowitz, Ooi and Pedersen 2012). Sceptics: Cederburg et al. (2020), Zakamulin (2014) | Compare four overlays on the design sample, below |
| 6. Tax | Trade less, let winners run (Israel and Moskowitz 2012; Novy-Marx and Velikov 2016) | Buy in the top tenth, sell below the top fifth; results after tax |
| 7. Only works for some account sizes | Impact grows with the square root of size | Reported from Rs 1 lakh to Rs 1,000 crore |

The lottery-stock effect (Bali, Cakici and Whitelaw 2011) was considered and left out in advance:
Sharma and Chakraborty find no overpricing of such stocks in India.

**Overlays compared:** none; volatility scaling to 15% with 126 days of returns, never above 100%;
trend, invested only while the Nifty 500 is above its 200-day average, checked every 20 sessions;
and both together. The one with the smallest worst fall wins, provided its Sharpe ratio is not below
that of no overlay. Cash earns the risk-free rate.

Further ideas may be tried on the design sample. Each is logged in `results/round2_log.json` and
counted as a try.

## What would count as success

The strategy is called supported only if all four round 1 criteria hold on the exam: net Sharpe ratio
above the market's; four-factor alpha with t above 2; whole-process p below 5%; deflated Sharpe ratio
above 0.95 counting every try of both rounds.

Five targets for the other weaknesses are reported next to them:

* the best five stocks give less than 20% of the gain;
* still ahead of the equal-weight universe without its best year;
* the worst fall is at most two thirds of the market's;
* return after tax above that of the market index after tax;
* Sharpe ratio above the market's with Rs 100 crore, and fixed fees below 1% a year with Rs 1 lakh.

The frozen round 1 strategy is run on the exam years as well, as a comparison. If the exam is failed,
the README says so, and these years are used up too.

## Log of the design work

* **Four signals, 50 holdings, four parts:** four-factor alpha 3.7% a year (t = 2.5), against 4.8% (t = 1.5) for the
  round 1 strategy. Return 20.3% a year against 25.6%, worst fall −32% against −40%.
* **Overlays:** volatility scaling and the trend rule both lowered the Sharpe ratio, so neither may be used. Looking at
  the trend at four different times, averaging twelve trend lengths, and a faster volatility estimate (Harvey et al.
  2018) were tried as well, with the same outcome.
* **Gold:** a fixed 25% in a gold fund, restored once a year, cut the worst fall to −25% and raised the Sharpe ratio
  from 0.89 to 0.98. Gold is a separate asset, so criteria 1 to 4 are judged on the stock part alone, and the target
  for falls on the whole portfolio. The published evidence is mixed: Baur and McDermott (2010) find gold a safe haven
  for the US and the main European markets, but not for large emerging ones. The exam years decide.

## The frozen design and how the exam is read

Written before the exam was opened.

**Strategy.** Four signals with equal weight, 50 holdings, sold below rank 100, four equal parts each rebalanced every
20 sessions, Rs 1 crore, no overlay. Next to it, the same portfolio with 25% in gold, restored every 250 sessions.
It starts at the last close of 1996 and ends on 30 June 2011.

* Criteria 1 to 4 are judged on the stock part. The benchmark is the IIM Ahmedabad market return with dividends.
* The p-value compares the information ratio against the equal-weight universe with the same figure on 200 synthetic
  markets of the exam years, made as in round 1. The strategy is fixed, so there is no selection to repeat.
* The deflated Sharpe ratio counts 158 tries: 148 of round 1 and 10 of round 2.
* The target for falls is judged with gold. The others come from `alphaquality/ledger.py`, which shares only the cost rates with the
  backtester. Flat fees are the depository charge per sale.
* Costs and tax use today's rates for every year. Real costs before 2001 were higher, so results with double costs and
  with 0.5% brokerage on each trade are shown as well.

**What was seen of the exam years beforehand.** The number of eligible stocks, their traded value, and single stock-days
while fixing data errors. No return of any portfolio, signal or index.

**Exam data, as built** (`alphaquality/data/early.py`)

* 4,154 sessions from November 1994 to June 2011. NSE stopped serving files before the last 420 days were fetched; these
  come from a public copy of the same archive. On 3,806 days available from both, 3,787 files are identical byte for
  byte and 19 differ by at most a few rows.
* Until the end of 2001 series BE was a parallel market for electronic shares. EQ is used when a stock traded in both.
* Splits and bonuses without a notice are found from the day's average price: before July 2001 any move beyond the
  price limits of the time; later, a move beyond 28% that the first trade already shows.
* Percentage dividends use the face value of that day. Few dividends are on record before 2005, which lowers the
  strategy's return but not the benchmark's.
* NSE's old list and its daily notices agree on 1,777 of the 1,796 splits, bonuses and dividends found in both.
* Against Yahoo's adjusted prices (160 surviving companies, 428,381 stock-days) the median correlation is 0.994, and
  0.6% of days differ by more than 2%. The larger gaps are mostly splits that Yahoo does not adjust for.
* Gold is the monthly price in dollars times the daily rupee rate, less 1% a year, until India's first gold fund was
  listed in March 2007, and that fund afterwards.
* The market was far thinner: on a typical day of 1996 to 2002 the 300th most traded stock
  changed hands for Rs 1.5 to 5 lakh, in 1999 for Rs 8 lakh. Fewer than 500
  stocks were eligible in several of those years. Nothing in the strategy is changed for that.

## Result

The exam was opened on 25 December 2026 on commit `e351a7c`, and ran once. All four criteria hold: Sharpe ratio 0.92
against 0.48, four-factor alpha 8.5% a year (t = 3.49), p = 0.005, deflated Sharpe ratio 0.98. Three of the six targets
were missed: the worst fall with gold (−46.4%, needed −46.2%), the Sharpe ratio with Rs 100 crore (0.43 against 0.48) and
flat fees with Rs 1 lakh (1.8%, needed 1%). Numbers: `results/round2_exam.json` and `results/round2_ledger_round2_exam.json`.

**Correction to the table of weaknesses.** Israel and Moskowitz (working paper, 2011) find that turnover is a poor guide
to tax: momentum trades far more than value and is taxed no more. The case for trading less rests on costs (Novy-Marx and
Velikov 2016).

**Probability of backtest overfitting** (Bailey et al. 2017), computed after the exam and on the design years only: 22%
for the ten tries of round 2 and 35% for all 154 rule-based tries. The frozen design lands in the worse half in 1% and
18% of the splits. Round 1 reported 70% for its 144 variants on 2011 to 2019; on 2011 to 2026 the same variants give 25%,
so the lower figure comes from the longer sample and is not an improvement. Numbers: `results/round2_overfitting.json`.

## The transformer on the exam years

Written after the exam above and before the transformer was run on any of these years.

**Question.** Round 1's transformer replaces its portfolio about ten times a year, the round 2 strategy about once. Is
that worth the risk and the price?

**What is run, once.** January 2000 to June 2011, with everything as in round 1: the same features, network, five random
seeds and training settings, refitted every year on the past only; 20 holdings, sold below rank 60, every 5 sessions,
Rs 1 crore. The weekly training dates start 13 months after the data do (December 1995), as in round 1, so the first refit
also learns from four years. Few stocks were eligible at first: about 110 in December 1995, 435 in June 1996.

**Is the churn worth it?** Judged against the round 2 strategy on the same days. All four must hold:

1. risk: a higher Sharpe ratio after costs;
2. risk: a worst fall that is no deeper;
3. price: a higher return after costs and tax;
4. price: a higher Sharpe ratio with double costs.

The difference in return is called clear only if its t-statistic is above 2.

**Is its edge proven?** The four criteria of the exam: Sharpe ratio above the market, four-factor alpha with t above 2,
deflated Sharpe ratio above 0.95 (158 tries, of which the transformer is one), and p below 5% on 100 synthetic markets.
The networks are not trained again on each of these, which would take days: the ones trained on the real past judge the
synthetic markets.

**What it can change.** Nothing in the round 2 strategy, which stays frozen, and nothing in the transformer. The round 2
strategy already holds its portfolio on the first day, and the transformer pays to build one. Real costs before 2004
were higher than today's, which counts against the strategy that trades more. The transformer was picked for its results
on 2015 to 2019 and had been tested once before, on 2020 to 2026.

**Before opening.** Trained again on 2020 to 2026 on the laptop, the transformer gave 26.0% a year, where round 1 had
published 26.4%. The data had not changed. On one and the same machine, a T4 GPU, the code of round 1 and today's code give
identical rankings after full training, so the gap is rounding on the laptop's GPU, which training amplifies. On the T4 the
result is 26.5%. The networks for the exam years were trained on the T4, with the same inputs, random start and code.

**Result.** Opened on 2026-12-25 on commit `16f1f61`, once. None of the four conditions for the churn holds: Sharpe ratio after costs
0.26 against 0.74, worst fall −72.8% against −65.2%, return after costs and tax 8.6% against 18.3%, Sharpe ratio with
double costs −0.07 against 0.64. The difference is −8.5% a year (t = −2.05). Of the criteria for its edge, the Sharpe ratio (market:
0.39), the four-factor alpha (t = −0.91) and the deflated Sharpe ratio (0.36) fail. The synthetic markets were stopped after
that, because they could not change the verdict. Numbers: `results/transformer_exam.json`.

## Stress tests of the round 2 strategy

Written before they were run. Nothing in the strategy changes, whatever they show. Each test changes one thing and runs on
both periods, 1997 to 2011 and 2011 to 2026: the number of stocks, when to sell, how often to trade, the look-back, one
signal left out, trading up to ten days late, other starting days, costs up to three times as high, only the most traded
stocks, a random half of all stocks (ten draws), errors in the prices, a total loss when a stock stops trading, and the
strategy without its ten best stocks. **A test holds if the Sharpe ratio stays above the market's in every variant and in
both periods.** Reported without a pass mark: the market's five deepest falls in each period, each third of each period on
its own, and 10,000 five-year futures drawn by stationary bootstrap (Politis and Romano 1994).

The list follows the protocol of Arnott, Harvey and Markowitz (2019), which asks whether results are robust to minor
changes and to structural change, and common practice for the rest.

**Result.** All thirteen tests hold: in all 94 runs the Sharpe ratio is above the market's. Run on a T4 GPU, where the
unchanged strategy gives 27.1% and 20.4% a year. Numbers: `results/stress_exam.json` and `results/stress_design.json`.

**Found afterwards: ties.** The share of rising days takes only about 29 different values for every 100 stocks. The code
leaves equal values in the order in which the sort returns them, and that order differs between a CPU and a GPU. The exam
ran on a GPU: 27.1% a year, the same on a T4. A CPU gives 26.7%, Sharpe 0.91 and a worst fall of 64.9%. With ties settled
the same way both give 26.8%, and twelve random orders on a GPU gave 27.0% to 27.3%. The code stays as it was in the exam.

## Monte Carlo: random stock pickers

Written before it was run. In each period 10,000 random pickers follow every rule of the frozen strategy: 50 of the same
stocks, four parts, the same selling rule and the same costs. Only their ranking is drawn by lot. A random score keeps part
of itself from one date to the next, set so that the pickers trade as much as the strategy does. **The strategy passes if
fewer than 5% of the pickers reach its Sharpe ratio, in both periods.** The last five years are part of the second period
and are reported on their own without a pass mark.

**Result.** Passed. None of the 10,000 pickers reached the strategy's Sharpe ratio in 1997 to 2011 (0.92, best picker
0.72, middle picker 0.39) or in 2011 to 2026 (0.89, best 0.65, middle 0.39). The first period counts for more, because the
strategy was designed on the second. In the last five years alone 12% of the pickers were as good, so there luck cannot be
ruled out. Numbers: `results/montecarlo_exam.json` and `results/montecarlo_design.json`.

**Found afterwards: order sizes.** With Rs 1 crore, 32% of the orders of 1997 to 2011 were larger than a tenth of the stock's
daily trading and 5% larger than a whole day's. The cost formula charges for this, but such orders may not fill at all. With
Rs 10 lakh the shares are 5.5% and 0.1%, and the return is 28.8% a year instead of 27.1%, so the result does not rest on them.

**Found afterwards: small accounts.** An earlier version of the README called Rs 25 lakh the practical minimum, from counting
the shares that cost more than their slot. A replay with whole shares, which passes over shares that are too dear, puts it at
about Rs 5 lakh, and at about Rs 1 lakh when trading once a month. Numbers: `results/accounts.json`.
