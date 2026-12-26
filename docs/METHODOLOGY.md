# Methodology

How the numbers in the README are made. The rules that were fixed in advance are in
[PROTOCOL.md](PROTOCOL.md); this page covers how they are carried out.

## 1. Data

**Prices.** NSE's daily bhavcopy archive, every session from 4 January 2010, including weekend sessions
(4,213 files, 7.4 million rows). It lists what traded on each day, so companies that later failed or were
delisted are in it. Of the 1,431 companies that were ever among the 500 most traded, 229 no longer trade.

**One company, one series.** Tickers are joined through NSE's rename list and the issuer part of the ISIN.
Only equity shares are used (`INE...01`), checked row by row, so rights entitlements, DVRs and bonds of the
same issuer stay out.

**Corporate actions.** The bhavcopy's previous close is not adjusted, so a 1:1 bonus looks like a 50% crash.
The builder reads NSE's own notices:

| Event | Treatment |
|---|---|
| Split, bonus | Old price restated, but only if the opening price confirms it |
| Dividend | Added to that day's return |
| Rights issue, spin-off, capital reduction | The notice gives no usable value, so the holding is carried over at the day's average price |
| Moved or cancelled date | Ignored: a date counts only if the last file before it still lists it |
| Overnight gap above 28% with no notice | Read as a split if the ratio is simple, otherwise set to zero (14 cases in the universe) |
| Dividend above 80% of the price | The holder is treated as paid out; what is left of the company starts a new history |

**Checks.** Daily returns were compared with Yahoo's independently adjusted prices for 100 companies:
median correlation 0.9994, and 0.09% of 325,752 stock-days differ by more than 1%. The largest differences
examined were errors on Yahoo's side. The 90 most extreme days left in the universe were also reviewed; none
was produced by an adjustment. An end-to-end test builds a small fake archive containing each case above.

**Benchmarks.** Nifty 500 and Nifty200 Momentum 30 with dividends, from NSE's daily index files and the
dividend yields in them. Sessions without an index file, mostly before June 2012, use the market return of
the IIM Ahmedabad factor data. That data also supplies the four factors and the risk-free rate.

## 2. Signals

All are computed at the close of day *t* from data up to *t*. Residuals come from regressing a stock's daily
returns on the Nifty 50.

| Name | Definition |
|---|---|
| V8 | Alpha / downside residual volatility over 21 sessions, averaged over 48 days |
| Alpha Quality, 12 months | The same ratio over 12 months, skipping the most recent one |
| Residual momentum | Alpha / total residual volatility over the same window (Blitz, Huij and Martens 2011) |
| Plain momentum | Return over the same window |

## 3. Backtest engine

`alphaquality/engine.py` simulates many strategies in many markets at once as (markets, strategies, stocks)
tensors. The same code runs on NVIDIA and Intel GPUs and on a CPU.

* Decide at the close of day *t*; trade at the volume-weighted average price of day *t+1*.
* A stock locked at its upper circuit cannot be bought, and one locked at its lower circuit cannot be sold.
* A holding is kept until its rank falls below the sell line, which is a multiple of the number of holdings.
  New positions get an equal share. A position that grows beyond 1.5 times its share is trimmed by a third
  of the excess.
* Costs per trade: 0.1% STT on both sides, 0.015% stamp duty on purchases, exchange and SEBI fees with GST,
  Rs 15.34 per stock sold, half a spread of 5 bp, and impact of one daily volatility times the square root of
  the order's share of median daily traded value. A sale never costs more than it raises. Today's rates are
  applied to every year.
* A stock that stops trading for 21 sessions is marked down 30%, in line with Shumway (1997).

## 4. Learned rankings

`alphaquality/learn.py` uses 23 price-and-volume features, each turned into a rank across stocks on that date.
The target is the rank of the return from tomorrow's average price over the next 21 sessions. Models learn
from weekly dates and are refitted every January on data whose outcomes were already known.

* **Ridge regression**, solved in closed form.
* **Feed-forward network**, two hidden layers.
* **Transformer** in which the stocks of one date attend to each other, a small version of the architecture
  in Kelly, Kuznetsov, Malamud and Xu (2025).

Each network is an average of five random starts. All years and starts train together as one batched program.
The latest 15% of each training period decides when to stop. No setting was tuned.

## 5. Guarding against self-deception

| Tool | Question it answers |
|---|---|
| Plateau rule | Is the chosen variant good together with its neighbours, or a lone peak? |
| Probability of backtest overfitting (Bailey et al. 2017) | How often does the best variant in one half of the data fall below the median in the other half? |
| Deflated Sharpe ratio (Bailey and López de Prado 2014) | Is the Sharpe ratio higher than the best of that many lucky tries? |
| Synthetic-market audit (after Nikolopoulos 2026) | How often does the whole search find something this good where there is nothing to find? |
| Locked holdout | Does it work on years that played no part in any choice? |

**The synthetic markets.** On each day a coin decides whether every stock's market-adjusted return keeps its
sign or flips. Volatility, correlations, listings, liquidity and costs stay as they were, but past winners no
longer predict anything. The full search of 144 variants, including the choice of a winner, is repeated on each.

**The lock.** `research/run.py holdout` refuses to run while there are uncommitted changes and refuses to run
a second time. The commit it ran on is stored with the results.

## 6. Round 2

**Strategy** (`research/round2.py`). Four ranks between 0 and 1, averaged with equal weight: residual momentum (section 2),
nearness to the highest close of the past year (George and Hwang 2004), the share of rising minus falling days over the
year before the last month (after Da, Gurun and Warachka 2014), and low volatility over the past year (Blitz and van Vliet
2007). It buys the best 50 of the 500 most traded stocks in equal amounts and sells a stock that drops below rank 100. The
money is split in four parts that trade every 20 sessions, five sessions apart. Nothing is trained and no weight is tuned.

**Data from 1994 to June 2011** (`alphaquality/data/early.py`). The same daily files as in section 1, with the traps of that
time: dividends quoted as percentages, a parallel market for electronic shares, splits and bonuses missing from the records, and
other price limits.

**Second simulator** (`alphaquality/ledger.py`). It follows every purchase to its sale in plain Python and shares only the
cost rates with the engine. It adds short-term and long-term gains tax, account sizes, whole shares at real prices, a log of every
order, and the gain of every single stock.

**Checks.** One exam on years no design choice had seen, 200 synthetic markets, the deflated Sharpe ratio over 158 tries, the
probability of backtest overfitting, 13 stress tests (`research/stress.py`)
and 10,000 random stock pickers that follow the same rules (`research/montecarlo.py`). The rules, everything tried and all
deviations are in [PROTOCOL_ROUND2.md](PROTOCOL_ROUND2.md).

## References

* Arnott, Harvey and Markowitz (2019). A backtesting protocol in the era of machine learning. *Journal of Financial Data Science*.
* Blitz and van Vliet (2007). The volatility effect: lower risk without lower return. *Journal of Portfolio Management*.
* Da, Gurun and Warachka (2014). Frog in the pan: continuous information and momentum. *Review of Financial Studies*.
* George and Hwang (2004). The 52-week high and momentum investing. *Journal of Finance*.
* Politis and Romano (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
* Agarwalla, Jacob and Varma (2013). Four factor model in Indian equities market. IIM Ahmedabad working paper.
* Bailey, Borwein, López de Prado and Zhu (2017). The probability of backtest overfitting. *Journal of Computational Finance*.
* Bailey and López de Prado (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*.
* Barroso and Santa-Clara (2015). Momentum has its moments. *Journal of Financial Economics*.
* Blitz, Huij and Martens (2011). Residual momentum. *Journal of Empirical Finance*.
* Blitz, Hanauer and Vidojevic (2020). The idiosyncratic momentum anomaly. *International Review of Economics & Finance*.
* Kelly, Kuznetsov, Malamud and Xu (2025). Artificial intelligence asset pricing models. NBER working paper 33351.
* Newey and West (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*.
* Nikolopoulos (2026). Spurious predictability in financial machine learning. arXiv 2604.15531.
* Novy-Marx and Velikov (2016). A taxonomy of anomalies and their trading costs. *Review of Financial Studies*.
* Shumway (1997). The delisting bias in CRSP data. *Journal of Finance*.
