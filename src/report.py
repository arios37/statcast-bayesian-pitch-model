"""
Draw the README figures and print the README numbers from the committed data.

    python -m src.report
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.export_posteriors import ROOT, load_summary, summary_frame  # noqa: E402
from src.visualize import best_and_worst_plot, shrinkage_plot  # noqa: E402

FIGURES = ROOT / "figures"


def headline(payload: dict) -> dict:
    """Every number the README quotes from the full-season fit."""
    league = payload["league"]
    df = summary_frame(payload)
    pitchers = df[~df["positionPlayer"]]
    return {
        "pitchers": len(pitchers),
        "spread_per_100": 100 * league["spread"],
        "half_trust_pitches": (league["pitchSD"] / league["spread"]) ** 2,
        "clearly_better": int((pitchers["probBetter"] > 0.95).sum()),
        "clearly_worse": int((pitchers["probBetter"] < 0.05).sum()),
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
    print(f"Real pitchers in the fit:          {h['pitchers']}")
    print(f"Spread between pitchers:           {h['spread_per_100']:.2f} runs per 100 pitches")
    print(f"Pitches until data counts half:    {h['half_trust_pitches']:,.0f}")
    print(f"Better than average, 95% sure:     {h['clearly_better']}")
    print(f"Worse than average, 95% sure:      {h['clearly_worse']}")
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
