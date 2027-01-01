"""
Draw the README figures and print the README numbers from the committed data.

    python -m src.report
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.export_posteriors import ROOT, load_summary, summary_frame  # noqa: E402
from src.pooling import fit_pooling, pitcher_posteriors  # noqa: E402
from src.visualize import best_and_worst_plot, shrinkage_plot  # noqa: E402

FIGURES = ROOT / "figures"


def refit_subset(payload: dict, df: pd.DataFrame) -> dict:
    """Spread and clear calls when the league is fit on these pitchers only."""
    n, ybar = df["nPitches"], df["rawMeanDRE"]
    fit = fit_pooling(n, ybar, payload["league"]["pitchSD"])
    p_better = pitcher_posteriors(fit, n, ybar)["p_better"]
    return {
        "spread_per_100": 100 * fit.tau_mean,
        "better": int((p_better > 0.95).sum()),
        "worse": int((p_better < 0.05).sum()),
    }


def headline(payload: dict) -> dict:
    """Every number the README quotes from the full-season fit."""
    league = payload["league"]
    df = summary_frame(payload)
    pitchers = df[~df["positionPlayer"]]
    better = pitchers.loc[pitchers["probBetter"] > 0.95, "probBetter"]
    worse = pitchers.loc[pitchers["probBetter"] < 0.05, "probBetter"]
    low = pitchers[pitchers["nPitches"] < 300]
    high = pitchers[pitchers["nPitches"] >= 300]
    return {
        "pitchers": len(pitchers),
        "spread_per_100": 100 * league["spread"],
        "spread94_per_100": [100 * x for x in league["spread94"]],
        "half_trust_pitches": (league["pitchSD"] / league["spread"]) ** 2,
        "half_trust_94": [(league["pitchSD"] / x) ** 2 for x in league["spread94"][::-1]],
        "better": len(better),
        "worse": len(worse),
        "expected_false_calls": float((1 - better).sum() + worse.sum()),
        "colorado_in_worse": int((pitchers.loc[worse.index, "team"] == "COL").sum()),
        "without_colorado": refit_subset(payload, pitchers[pitchers["team"] != "COL"]),
        "only_300_up": refit_subset(payload, high),
        "raw_under_300": 100 * np.average(low["rawMeanDRE"], weights=low["nPitches"]),
        "raw_300_up": 100 * np.average(high["rawMeanDRE"], weights=high["nPitches"]),
        "best": pitchers.sort_values("posteriorMean").head(10),
        "worst": pitchers.sort_values("posteriorMean").tail(10)[::-1],
        "best_raw": pitchers.sort_values("rawMeanDRE").head(10),
    }


def main() -> None:
    payload = load_summary()
    FIGURES.mkdir(exist_ok=True)
    for name, fig in {
        "shrinkage_plot.png": shrinkage_plot(payload),
        "pitcher_effects.png": best_and_worst_plot(payload),
    }.items():
        fig.savefig(Path(FIGURES) / name, dpi=150)
        plt.close(fig)

    h = headline(payload)
    lo, hi = h["spread94_per_100"]
    nlo, nhi = h["half_trust_94"]
    nc = h["without_colorado"]
    print(f"Pitchers in the fit:              {h['pitchers']}")
    print(f"Spread, runs per 100 pitches:     {h['spread_per_100']:.2f} ({lo:.2f} to {hi:.2f})")
    print(f"Pitches until data counts half:   {h['half_trust_pitches']:,.0f} ({nlo:,.0f} to {nhi:,.0f})")
    print(f"95% likely better than average:   {h['better']}")
    print(f"95% likely worse than average:    {h['worse']} ({h['colorado_in_worse']} from Colorado)")
    print(f"Expected mistakes in those calls: {h['expected_false_calls']:.1f}")
    print(f"Without Colorado:                 {nc['better']} better, {nc['worse']} worse, "
          f"spread {nc['spread_per_100']:.2f}")
    print(f"Only 300 or more pitches:         {h['only_300_up']['better']} better, "
          f"{h['only_300_up']['worse']} worse")
    print(f"Raw mean under 300 pitches:       {h['raw_under_300']:+.2f}")
    print(f"Raw mean at 300 or more:          {h['raw_300_up']:+.2f}")
    for label in ("best", "worst", "best_raw"):
        print(f"\n{label} (runs per 100 pitches)")
        for p in h[label].itertuples():
            lo, hi = (100 * x for x in p.ci90)
            print(
                f"  {p.name:24s} {p.team:4s} n={p.nPitches:5,d}  raw {100 * p.rawMeanDRE:+.2f}"
                f"  pooled {100 * p.posteriorMean:+.2f}  90% [{lo:+.2f}, {hi:+.2f}]"
            )


if __name__ == "__main__":
    main()
