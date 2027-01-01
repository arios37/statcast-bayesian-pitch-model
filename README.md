# How much do MLB pitchers really differ?

[![CI](https://github.com/arios37/statcast-bayesian-pitch-model/actions/workflows/ci.yml/badge.svg)](https://github.com/arios37/statcast-bayesian-pitch-model/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Jose Espada threw 29 pitches in 2025 and had the best run value per pitch of any pitcher who threw
at least 10. Nobody thinks he was the best pitcher in baseball. This project works out how much of a
pitcher's run value to believe, given the number of pitches.

It uses 709,144 Statcast pitches from the 2025 regular season and a Bayesian hierarchical model.
Each pitcher's raw average gets pulled toward the league by the amount the data calls for.

**[Look up any pitcher in the live app](https://arios37.github.io/statcast-bayesian-pitch-model/)**

## What I found

Run value is the change in expected runs on each pitch. Negative is good for the pitcher. Everything
here is per 100 pitches unless I say otherwise.

- **Pitchers really do differ.** The spread between them, one standard deviation, is
  about 0.60 runs per 100 pitches, with a 94% interval of 0.52 to 0.68. Over a starter's full season
  that is about 17 runs. On one pitch it is nothing. A single pitch varies by 0.225 runs, and the
  spread is 0.006.
- **It takes about 1,400 pitches to trust a pitcher's own number as much as the league's.** The 94%
  interval is about 1,100 to 1,900. That is half a season for a starter and more than a full one for
  most relievers.
- **Only a few stand out.** I fit 803 pitchers. 25 of them each have a better than 95% chance of
  being better than average, and 13 of being worse. Expect about one of those 38 calls to be wrong.
  Average means the average pitcher, with everyone counted once.
- **That list depends on who is in the league.** Six of the 13 pitched for Colorado. Leave Colorado out
  and it is 19 better and 4 worse, with a spread of 0.53. Keep only pitchers with 300 or more pitches
  and it is 15 better and 14 worse, because the average pitcher they face gets better.

| Pitcher | Pitches | Raw | Pooled | 90% interval |
|---|---:|---:|---:|---:|
| Tarik Skubal | 2,849 | -1.80 | -1.18 | -1.76 to -0.61 |
| Aroldis Chapman | 917 | -2.53 | -0.96 | -1.75 to -0.19 |
| Nathan Eovaldi | 1,919 | -1.68 | -0.94 | -1.59 to -0.29 |
| Yoshinobu Yamamoto | 2,717 | -1.46 | -0.94 | -1.52 to -0.36 |
| Trevor Rogers | 1,627 | -1.80 | -0.94 | -1.62 to -0.26 |
| Jose Espada | 29 | -5.83 | -0.06 | -1.04 to +0.92 |

Chapman's raw number beats Skubal's. Skubal still ranks first, on
three times as many pitches.

![Best and worst pitchers after pooling](figures/pitcher_effects.png)

Five of the ten worst pitched for Colorado. That is probably Coors Field, at least in
part. The model does not adjust for ballpark, and I have not split home and road.

![Raw means against pooled estimates](figures/shrinkage_plot.png)

## How it works

```
raw mean of pitcher j  ~  Normal(alpha_j, sigma^2 / n_j)
alpha_j                ~  Normal(mu, tau^2)
mu                     ~  Normal(0, 0.1^2)
tau                    ~  HalfNormal(0.05)
```

`tau` is the real spread between pitchers, as a standard deviation. The model learns it from the whole league, then uses it
to decide how hard to pull each pitcher.

With no other inputs, a pitcher's pitch count and average carry all the information. So the full
season fits in under a second with no sampling. `mu` and `alpha` integrate out on paper, and `tau`
goes on a grid. The code is in [src/pooling.py](src/pooling.py).

I check it three ways in [tests/test_pooling.py](tests/test_pooling.py): against brute-force
integration, against random draws, and on simulated leagues where I know the truth. There the 90%
intervals hold the true value about 90% of the time, even when the fake pitches are heavily skewed.

## What didn't work

I first built a pitch-level regression in PyMC. It uses velocity, spin, movement, location, count and
platoon side, with a random effect for each pitcher. It ran on 50,000 pitches from the 100 busiest
pitchers. I kept it, because what it gets wrong is useful.

- **It finds nothing clear at that size.** I saved seven of its nine effects, and all seven have a 94%
  interval that includes zero. Stuff and spin weren't saved. Across all 709,144 pitches, same-side
  matchups come out 0.0034 runs better for the pitcher, so small effects are there. 50,000 pitches is
  too few to see them.
- **It doesn't look like the data.** Real run values pile up near zero with a long right tail. The
  model draws a bell curve.

  ![Posterior predictive check](figures/ppc.png)

- **It treats location as a straight line.** A strike zone isn't one. Pitches on the edge average
  -0.030 runs and pitches way outside average +0.033. That gap is ten times the spread between
  pitchers, and a straight line can't show it.

Machine learning baselines do find some of that curve, but not much. This is 3-fold cross-validation
on 50,000 pitches:

| Model | R² in sample | R² out of sample |
|---|---:|---:|
| Linear regression | 0.001 | 0.000 |
| Random forest | 0.136 | 0.021 |
| Gradient boosting | 0.185 | 0.004 |

The in-sample column is what overfitting looks like. Out of sample, the best model explains 2% of a
single pitch.

## Limits

- **No adjustment for ballpark, defense, catcher or opponent.** A pitcher's number includes all of
  them.
- **One team per pitcher.** Anyone traded in 2025 carries a single team label for the whole season.
- **I haven't tested it on new data.** The right test is whether first-half estimates predict the
  second half better than raw averages do. That needs the pitch-level download.
- **Two games are missing.** My download started March 20 and skipped the Tokyo games on March 18
  and 19. The code is fixed. The committed data isn't.
- **Don't trust the intervals under 300 pitches.** The model assumes skill and pitch count are
  unrelated. Pitchers under 300 average +1.24, and everyone else averages -0.07. Some of that is
  worse pitchers, and some is bad luck getting a pitcher sent down. This data can't split the two.
- **Position players are left out of the league numbers.** I drop anyone whose fastest pitch averages
  under 80 mph, plus eight hitters I picked out by hand.
- **One noise level for everyone.** The model gives every pitcher the same pitch-to-pitch variance.
- **The out-of-sample R² values come from saved output.** I worked them out from the cross-validated
  errors in notebook 04.

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/arios37/statcast-bayesian-pitch-model.git
cd statcast-bayesian-pitch-model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

make results     # refit every pitcher, redraw the figures, print the numbers above
make test
```

None of that needs a download. The season summary is in the repo: pitch count, mean run value and
pitch mix for 864 pitchers and position players.

To start from raw pitches, run `make data` (about 5 minutes) and then `make results-from-pitches`.
The notebooks need that download too. They are numbered in reading order.

To run the app on your own machine:

```bash
cd frontend
npm install
npm run dev
```

## Layout

```
src/pooling.py             the full-season model
src/export_posteriors.py   refits it and writes the app's data
src/report.py              figures and headline numbers
src/model.py               the PyMC regression
src/data.py, features.py   Statcast download and features
src/baseline.py            machine learning baselines
notebooks/                 the original analysis, with saved output
frontend/                  the React app and the season summary
tests/                     run offline, including a check of this README's numbers
```

Data is from Baseball Savant through [pybaseball](https://github.com/jldbc/pybaseball). Team, ERA and
innings are from the MLB API.

[MIT License](LICENSE)
