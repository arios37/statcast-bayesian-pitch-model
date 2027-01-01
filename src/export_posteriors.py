"""
Build the data file behind the web app and the README results.

posteriors.json holds one record per pitcher: pitch count, mean run value,
arsenal averages, and the pooled posterior. The committed file already has the
2025 season in it, so the posteriors can be refit without downloading anything.

Usage:
    python -m src.export_posteriors                 # refit from the committed summary
    python -m src.export_posteriors --from-pitches  # recompute the summary from
                                                    # the season parquet first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pooling import PooledFit, fit_pooling, pitcher_posteriors

ROOT = Path(__file__).resolve().parent.parent
POSTERIORS_JSON = ROOT / "frontend" / "public" / "data" / "posteriors.json"

MIN_PITCHES = 10
# Position players who pitch in blowouts mostly lob it in. Anyone whose fastest
# pitch averages less than this is treated as one.
LOB_MPH = 80.0
# These hitters threw harder than that in 2025.
HARD_THROWING_HITTERS = {
    676701,  # Alan Trejo
    683766,  # Christian Koss
    656896,  # Emmanuel Rivera
    571771,  # Enrique Hernández
    596142,  # Gary Sánchez
    669707,  # Jared Triolo
    640902,  # Jhonny Pereda
    676609,  # José Caballero
}


def load_summary(path: Path = POSTERIORS_JSON) -> dict:
    """Read the committed season summary."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summary_frame(payload: dict) -> pd.DataFrame:
    """One row per pitcher: everything except the arsenal."""
    rows = [{k: v for k, v in p.items() if k != "pitches"} for p in payload["pitchers"].values()]
    return pd.DataFrame(rows)


def recompute_summary(payload: dict, pitches: pd.DataFrame) -> dict:
    """
    Recompute pitch counts, means and arsenals from cleaned pitch-level data.

    Names, teams, ERA and innings don't come from Statcast pitches. They carry
    over from the existing file, matched on MLBAM id.
    """
    groups = dict(tuple(pitches.groupby("pitcher")))
    pitchers = {}
    for name, old in payload["pitchers"].items():
        df = groups.get(old["pitcherId"])
        if df is None or len(df) < MIN_PITCHES:
            continue
        arsenal = {}
        for code, g in df.groupby("pitch_type"):
            if len(g) < 5:
                continue
            known = old["pitches"].get(code, {})
            arsenal[code] = {
                "name": known.get("name", code),
                "color": known.get("color", "#888888"),
                "velo": round(float(g["release_speed"].mean()), 1),
                "spin": None if g["release_spin_rate"].isna().all()
                else round(float(g["release_spin_rate"].mean())),
                "pfx_x": round(float(g["pfx_x"].mean()) * 12, 1),  # feet to inches
                "pfx_z": round(float(g["pfx_z"].mean()) * 12, 1),
                "usage": round(len(g) / len(df), 3),
                "rawDRE": round(float(g["delta_run_exp"].mean()), 4),
            }
        pitchers[name] = {
            **old,
            "pitches": arsenal,
            "nPitches": len(df),
            "rawMeanDRE": round(float(df["delta_run_exp"].mean()), 6),
        }
    return {
        **payload,
        "_meta": {
            **payload["_meta"],
            "totalPitches": len(pitches),
            "totalPitchers": len(pitchers),
            "pitchSD": round(float(pitches["delta_run_exp"].std()), 4),
            "statcastPulled": pd.Timestamp.now().date().isoformat(),
        },
        "pitchers": pitchers,
    }


def refit(payload: dict) -> tuple[dict, PooledFit]:
    """
    Refit the pooled model and write each pitcher's posterior back.

    The league mean and spread come from real pitchers only. Position players
    still get a posterior, but they don't get a vote on what a pitcher looks like.
    """
    sigma = payload["_meta"]["pitchSD"]
    records = list(payload["pitchers"].values())
    n = np.array([p["nPitches"] for p in records], dtype=float)
    ybar = np.array([p["rawMeanDRE"] for p in records])
    lob = np.array([
        max((pt["velo"] for pt in p["pitches"].values()), default=0.0) < LOB_MPH
        or p["pitcherId"] in HARD_THROWING_HITTERS
        for p in records
    ])

    fit = fit_pooling(n[~lob], ybar[~lob], sigma)
    post = pitcher_posteriors(fit, n, ybar)

    pitchers = {}
    for (name, old), position_player, row in zip(
        payload["pitchers"].items(), lob, post.itertuples(index=False), strict=True
    ):
        pitchers[name] = {
            **old,
            "positionPlayer": bool(position_player),
            "posteriorMean": round(row.mean, 6),
            "posteriorSD": round(row.sd, 6),
            "ci90": [round(row.lo, 6), round(row.hi, 6)],
            "probBetter": round(row.p_better, 4),
        }

    lo, hi = fit.tau_interval(0.94)
    league = {
        "mean": round(fit.mu_mean, 6),
        "spread": round(fit.tau_mean, 6),
        "spread94": [round(lo, 6), round(hi, 6)],
        "pitchSD": sigma,
        "nPitchersFit": int((~lob).sum()),
    }
    return {**payload, "league": league, "pitchers": pitchers}, fit


def main() -> None:
    parser = argparse.ArgumentParser(description="Refit pitcher posteriors for the app")
    parser.add_argument(
        "--from-pitches", action="store_true",
        help="recompute the pitcher summary from the season parquet before refitting",
    )
    parser.add_argument("--output", type=Path, default=POSTERIORS_JSON)
    args = parser.parse_args()

    payload = load_summary()
    if args.from_pitches:
        from src.data import get_data  # pulls in pybaseball, which needs a network

        payload = recompute_summary(payload, get_data(year=payload["_meta"]["year"]))
    payload, _ = refit(payload)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    league = payload["league"]
    print(f"{len(payload['pitchers'])} pitchers written to {args.output}")
    print(f"League mean {league['mean']:+.5f}, spread between pitchers {league['spread']:.5f}")


if __name__ == "__main__":
    main()
