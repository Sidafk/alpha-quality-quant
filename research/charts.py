"""Draw the README charts from the files in results/.   python research/charts.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "docs" / "charts"
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", quiet="#a3a3a3",
                  s1="#257de0", s2="#f47230", s3="#00b894"),
    "dark": dict(surface="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#2a2f36", quiet="#6e7681",
                 s1="#338ced", s2="#e76624", s3="#00a888"),
}
SIGNALS = {"v8": "V8 score (1 month)", "aq_12_1": "Alpha Quality, 12 months", "residual_12_1": "Residual momentum",
           "momentum_12_1": "Plain momentum"}


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def frame(t, height=4.0, **kw):
    fig, ax = plt.subplots(figsize=(8.4, height), **kw)
    fig.patch.set_facecolor(t["surface"])
    for a in np.atleast_1d(ax):
        a.set_facecolor(t["surface"])
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_color(t["quiet"])
        a.tick_params(colors=t["soft"], labelsize=9.5, length=0)
        a.set_axisbelow(True)
    return fig, ax


def title(ax, t, head, sub):
    ax.text(0, 1.135, head, transform=ax.transAxes, fontsize=13, fontweight="bold", color=t["ink"], va="bottom")
    ax.text(0, 1.055, sub, transform=ax.transAxes, fontsize=9.8, color=t["soft"], va="bottom")


def growth(ax, t, dates, curves, ticks):
    """Log-scale growth of Rs 1, sampled weekly, each line named at its right end."""
    ends = []
    for name, color, daily in curves:
        level = np.r_[1.0, np.cumprod(1 + daily)]
        d = np.r_[dates[0] - np.timedelta64(1, "D"), dates]
        keep = np.unique(np.r_[np.arange(0, len(d), 5), len(d) - 1])
        ax.plot(d[keep], level[keep], color=color, lw=2, solid_capstyle="round", solid_joinstyle="round")
        ends.append([np.log(level[-1]), level[-1], name, color])
    ax.set_yscale("log")
    lo, hi = np.log(ax.get_ylim())
    ends.sort()
    for a, b in zip(ends, ends[1:]):                       # keep the end labels apart
        b[0] = max(b[0], a[0] + 0.085 * (hi - lo))
    for y, value, name, color in ends:
        ax.plot([1.012], [(y - lo) / (hi - lo)], "o", ms=7, color=color, transform=ax.transAxes, clip_on=False)
        ax.text(1.03, (y - lo) / (hi - lo), f"{name}  Rs {value:.1f}", transform=ax.transAxes, va="center", fontsize=9.8, color=t["ink"])
    ax.set_yticks(ticks, [f"Rs {x:g}" for x in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(dates[0], dates[-1])


def strategy(t):
    a, b = np.load(RESULTS / "search_design.npz"), np.load(RESULTS / "holdout_curves.npz")
    best = read("search")["index"]
    dates = np.r_[a["dates"], b["dates"]]
    fig, ax = frame(t, 4.3)
    growth(ax, t, dates, [("Strategy, after costs", t["s1"], np.r_[a["daily"][best], b["rule"]]),
                          ("Nifty 500 with dividends", t["s2"], np.r_[a["nifty500"], b["nifty500"]]),
                          ("Every stock, equal weight", t["s3"], np.r_[a["universe"], b["universe"]])], (1, 2, 5, 10, 20, 50))
    ax.axvline(b["dates"][0], color=t["quiet"], lw=1)
    top = ax.get_ylim()[1]
    ax.text(b["dates"][0], top, " holdout, opened once ", fontsize=9.2, color=t["soft"], va="top", ha="left")
    ax.text(b["dates"][0], top, " design years ", fontsize=9.2, color=t["soft"], va="top", ha="right")
    title(ax, t, "Growth of Rs 1", "July 2011 to December 2026, log scale, 500 most traded NSE stocks including those later delisted")
    return fig


def exam(t):
    c = np.load(RESULTS / "round2_exam_curves.npz")
    fig, ax = frame(t, 4.3)
    growth(ax, t, c["dates"], [("Round 2, after costs", t["s1"], c["round 2"]), ("Indian market with dividends", t["s2"], c["market"]),
                               ("Every stock, equal weight", t["s3"], c["universe"])], (1, 2, 5, 10, 20))
    title(ax, t, "Growth of Rs 1 in the exam years", "January 1997 to June 2011, log scale, years no design choice had seen, opened once")
    return fig


def original(t):
    c = np.load(RESULTS / "original_curves.npz")
    fig, ax = frame(t, 4.0)
    growth(ax, t, c["dates"], [("V8 before costs", t["s1"], c["v8|point-in-time|before costs"]),
                               ("V8 after costs", t["s2"], c["v8|point-in-time|net"]),
                               ("Nifty 500 with dividends", t["s3"], c["bench"])], (0.2, 1, 5, 20, 80))
    title(ax, t, "The original V8 picks winners, but trading costs take all of it",
          "Growth of Rs 1 on point-in-time midcaps, July 2011 to December 2026, log scale")
    return fig


def audit(t):
    fake = np.array([o["holdout_ir"] for o in read("audit")])
    h = read("holdout")
    real = h["rows"][0]["ir_universe"]
    fig, ax = frame(t, 3.6)
    lo, hi = min(fake.min(), real) - 0.1, max(fake.max(), real) + 0.25
    ax.hist(fake, bins=np.arange(np.floor(lo * 10) / 10, hi, 0.1), color=t["s1"], edgecolor=t["surface"], linewidth=2)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.14)
    ax.vlines(real, 0, top * 1.04, color=t["ink"], lw=2)
    side = "right" if real > (lo + hi) / 2 else "left"
    ax.text(real, top * 1.06, f"real market: {real:.2f} (p = {h['p_value']:.3f})", ha=side, fontsize=9.8, color=t["ink"])
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.set_xlabel("Information ratio against the equal-weight universe, 2020 to 2026", fontsize=9.5, color=t["soft"])
    title(ax, t, f"The same search on {len(fake)} markets where nothing can be predicted", "Number of synthetic markets, by the result of the strategy the search picked")
    return fig


def montecarlo(t):
    fig, axes = frame(t, 6.2, nrows=3, sharex=True)
    windows = {**read("montecarlo_exam")["windows"], **read("montecarlo_design")["windows"]}
    for ax, (name, w) in zip(axes, windows.items()):
        edges, counts = np.array(w["edges"]), np.array(w["counts"])
        ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=t["s1"], edgecolor=t["surface"], linewidth=1.5)
        top = counts.max()
        ax.set_ylim(0, top * 1.3)
        ax.vlines(w["sharpe"], 0, top * 1.08, color=t["ink"], lw=2)
        ax.text(w["sharpe"], top * 1.12, f"the strategy: {w['sharpe']:.2f}", ha="center", fontsize=9.8, color=t["ink"])
        ax.text(0.0, 0.97, f"{name[0].upper()}{name[1:]}", transform=ax.transAxes, va="top", fontsize=10.5, color=t["ink"], fontweight="bold")
        ax.text(0.0, 0.80, f"{w['as_good_sharpe']:,} of 10,000 as good", transform=ax.transAxes, va="top", fontsize=9.8, color=t["soft"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Sharpe ratio after costs", fontsize=9.5, color=t["soft"])
    for line, up, look in (("10,000 random stock pickers against the strategy", 25, dict(fontsize=13, fontweight="bold", color=t["ink"])),
                           ("Same rules, same stocks, same costs, only the ranking is drawn by lot. Bars count the pickers", 9, dict(fontsize=9.8, color=t["soft"]))):
        axes[0].annotate(line, (0, 1), xycoords="axes fraction", xytext=(0, up), textcoords="offset points", va="bottom", **look)
    return fig


def variants(t):
    s, h = read("search"), read("holdout")
    fig, ax = frame(t, 4.0)
    rng = np.random.default_rng(0)
    for i, (key, label) in enumerate(SIGNALS.items()):
        k = [j for j, x in enumerate(s["specs"]) if x["signal"] == key]
        for shift, color, values in ((-0.17, t["s1"], s["sharpe"]), (0.17, t["s2"], h["all_variants_sharpe"])):
            ax.scatter([values[j] for j in k], i + shift + rng.uniform(-0.07, 0.07, len(k)), s=34, color=color,
                       edgecolors=t["surface"], linewidths=0.8, zorder=3)
            if s["index"] in k:
                ax.scatter(values[s["index"]], i + shift, s=120, facecolors="none", edgecolors=t["ink"], linewidths=1.6, zorder=4)
    marks = h["rows"][3]["sharpe"], s["rows"][2]["sharpe"]
    ax.set_yticks(range(len(SIGNALS)), SIGNALS.values(), color=t["ink"])
    ax.set_ylim(len(SIGNALS) - 0.5, -0.5)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    ax.set_xlabel(f"Sharpe ratio after costs. Nifty 500: {marks[1]:.2f} in the design years, {marks[0]:.2f} in the holdout", fontsize=9.5, color=t["soft"])
    for x, color, name in ((0.0, t["s1"], "design years, 2011 to 2019"), (0.32, t["s2"], "holdout, 2020 to 2026")):
        ax.plot([x + 0.008], [1.025], "o", ms=7, color=color, transform=ax.transAxes, clip_on=False)
        ax.text(x + 0.025, 1.025, name, transform=ax.transAxes, fontsize=9.8, color=t["ink"], va="center")
    ax.plot([0.61], [1.025], "o", ms=9, mfc="none", mec=t["ink"], mew=1.6, transform=ax.transAxes, clip_on=False)
    ax.text(0.63, 1.025, "the variant chosen", transform=ax.transAxes, fontsize=9.8, color=t["ink"], va="center")
    ax.text(0, 1.09, "All 144 variants, not only the chosen one", transform=ax.transAxes, fontsize=13, fontweight="bold", color=t["ink"])
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "Liberation Sans", "DejaVu Sans"], "svg.hashsalt": "alpha", "svg.fonttype": "path"})
    for draw in (exam, montecarlo, strategy, original, audit, variants):
        for mode, theme in THEMES.items():
            fig = draw(theme)
            fig.savefig(OUT / f"{draw.__name__}-{mode}.svg", bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
            plt.close(fig)
    print("wrote", len(list(OUT.glob("*.svg"))), "charts to", OUT.relative_to(ROOT))
