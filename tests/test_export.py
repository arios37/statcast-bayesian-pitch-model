"""
Tests for the committed season summary, the refit, and the README numbers.
"""

import re

import numpy as np
import pandas as pd
import pytest

from src.export_posteriors import (
    ROOT,
    load_summary,
    recompute_summary,
    refit,
    summary_frame,
)
from src.report import headline


@pytest.fixture(scope="module")
def payload():
    return load_summary()


def test_committed_file_matches_a_fresh_refit(payload):
    fresh, _ = refit(payload)
    league, old_league = dict(fresh["league"]), dict(payload["league"])
    assert league.pop("spread94") == pytest.approx(old_league.pop("spread94"), abs=2e-6)
    assert league == pytest.approx(old_league, abs=2e-6)
    for name, old in payload["pitchers"].items():
        new = fresh["pitchers"][name]
        assert new["ci90"] == pytest.approx(old["ci90"], abs=2e-6)
        for key in ("posteriorMean", "posteriorSD"):
            assert new[key] == pytest.approx(old[key], abs=2e-6)
        assert new["probBetter"] == pytest.approx(old["probBetter"], abs=2e-4)
        assert new["positionPlayer"] == old["positionPlayer"]


def test_summary_is_consistent(payload):
    df = summary_frame(payload)
    assert df["pitcherId"].is_unique
    assert len(df) == payload["_meta"]["totalPitchers"]
    # Pitchers under 10 pitches are left out, so the total falls just short.
    assert 0 <= payload["_meta"]["totalPitches"] - df["nPitches"].sum() < 100
    for p in payload["pitchers"].values():
        assert p["ci90"][0] < p["posteriorMean"] < p["ci90"][1]


def test_low_spread_from_the_subsample_sits_inside_its_own_uncertainty(payload):
    """The 50,000-pitch regression and the full season should not contradict each other."""
    assert payload["regression"]["spread"] < payload["league"]["spread"] < 0.0073


def test_recompute_from_pitches_matches_ids_and_units(payload):
    """Rebuild two pitchers from fake pitches and check every field that changes."""
    names = ["Tarik Skubal", "Paul Skenes"]
    small = {**payload, "pitchers": {n: payload["pitchers"][n] for n in names}}
    rng = np.random.default_rng(0)
    frames = []
    for i, name in enumerate(names):
        frames.append(pd.DataFrame({
            "pitcher": payload["pitchers"][name]["pitcherId"],
            "pitch_type": ["FF"] * 60 + ["CH"] * 40,
            "release_speed": 90.0 + i,
            "release_spin_rate": 2000.0,
            "pfx_x": -0.5,
            "pfx_z": 1.25,
            "delta_run_exp": rng.normal(0.01 * i, 0.2, 100),
        }))
    pitches = pd.concat(frames).sample(frac=1, random_state=0)
    out = recompute_summary(small, pitches)
    for i, name in enumerate(names):
        p = out["pitchers"][name]
        assert p["nPitches"] == 100
        assert p["rawMeanDRE"] == pytest.approx(frames[i]["delta_run_exp"].mean(), abs=1e-6)
        ff = p["pitches"]["FF"]
        assert (ff["velo"], ff["pfx_x"], ff["pfx_z"], ff["usage"]) == (90.0 + i, -6.0, 15.0, 0.6)
    assert out["_meta"]["pitchSD"] == pytest.approx(pitches["delta_run_exp"].std(), abs=1e-4)


def test_readme_numbers_match_the_model(payload):
    lines = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = " ".join(lines.split())
    h = headline(payload)
    nc = h["without_colorado"]
    assert f"I fit {h['pitchers']} pitchers" in readme
    assert f"about {h['spread_per_100']:.2f} runs per 100 pitches" in readme
    assert "interval of {:.2f} to {:.2f}".format(*h["spread94_per_100"]) in readme
    assert f"about {round(h['half_trust_pitches'], -2):,.0f} pitches" in readme
    lo, hi = (round(x, -2) for x in h["half_trust_94"])
    assert f"about {lo:,.0f} to {hi:,.0f}" in readme
    assert f"{h['better']} of them each" in readme
    assert f"and {h['worse']} of being worse" in readme
    assert f"those {h['better'] + h['worse']} calls" in readme
    assert round(h["expected_false_calls"]) == 1
    assert h["colorado_in_worse"] == 6 and "Six of the 13" in readme
    assert f"{nc['better']} better and {nc['worse']} worse" in readme
    busy = h["only_300_up"]
    assert f"{busy['better']} better and {busy['worse']} worse, because" in readme
    assert f"a spread of {nc['spread_per_100']:.2f}" in readme
    assert f"average {h['raw_under_300']:+.2f}" in readme
    assert f"averages {h['raw_300_up']:+.2f}" in readme

    rows = re.findall(r"^\| ([^|]+) \| ([\d,]+) \| ([+-][\d.]+) \| ([+-][\d.]+) \| "
                      r"([+-][\d.]+) to ([+-][\d.]+) \|$", lines, re.M)
    assert len(rows) == 6
    for name, n, raw, pooled, lo, hi in rows:
        p = payload["pitchers"][name]
        assert int(n.replace(",", "")) == p["nPitches"]
        expected = [p["rawMeanDRE"], p["posteriorMean"], *p["ci90"]]
        assert [float(x) for x in (raw, pooled, lo, hi)] == [round(100 * x, 2) for x in expected]
