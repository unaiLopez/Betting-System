# ⚽ Betting System: Can a Model Beat the Bookies in LaLiga?

> A machine-learning pipeline that predicts Spanish **LaLiga** match outcomes (home win / draw / away win)
> and runs a **leak-free, walk-forward backtest** of a value-betting strategy against real bookmaker odds.

<p align="center">
  <img src="docs/img/equity.png" alt="Cumulative profit of every model over 11 seasons" width="90%">
</p>

| 📅 Seasons | 🏟️ Matches | 👕 Teams | 🎯 Out-of-sample matches | 🏦 Bookmakers |
|:---:|:---:|:---:|:---:|:---:|
| 2005/06 → 2019/20 | 5,590 | 40 | 4,070 | Bet365 · Bwin · Interwetten · William Hill · VC Bet |

---

## 🧭 Table of contents

1. [💡 TL;DR](#-tldr)
2. [🚀 Quickstart](#-quickstart)
3. [🔧 How it works](#-how-it-works)
4. [📊 Results](#-results)
5. [🧠 Lessons learned](#-lessons-learned)
6. [🔮 Where to go next](#-where-to-go-next)
7. [🗂️ Project structure](#️-project-structure)
8. [🧪 Tests](#-tests)

---

## 💡 TL;DR

- 🏦 **The bookmakers win.** Their implied probabilities are the best predictor in this study (log-loss **0.943**).
  No model built on ratings, form and FIFA data beats them (best fundamentals model: 0.966).
- 💸 **No betting strategy shows a profit you can tell apart from luck.** With the best odds of five
  bookmakers, the models' ROI sits around **0% ± 6%** (95% CI) over thousands of bets.
- ✅ **The pipeline is honest.** Every feature uses only information available before kick-off, every
  season is predicted by a model trained only on earlier seasons, and tests enforce both rules.

That's not a failure. It's the right answer to the question, measured properly. 🎓

---

## 🚀 Quickstart

```bash
# 1. Install (Python ≥ 3.10)
pip install -e ".[dev]"

# 2. Run the full backtest: features → walk-forward models → betting simulation → report
python -m betting_system backtest                         # Bet365 odds, bet when edge > 3%
python -m betting_system backtest --book best --min-edge 0.05

# 3. Regenerate the README figures
python -m betting_system figures

# 4. Export the full feature dataset to CSV
python -m betting_system dataset

# 5. Run the tests
pytest
```

The backtest writes everything to `reports/`:

| File | What's inside |
|---|---|
| `REPORT.md` | Model scores, betting summary and baselines |
| `equity.png` | Cumulative profit of each model |
| `predictions.csv` | Out-of-sample probabilities for every match and model |
| `bets_<model>.csv` | Every simulated bet: pick, odds, edge, profit, Kelly bankroll |

**`--book` options:** `b365`, `bw`, `iw`, `wh`, `vc`, `ps` (Pinnacle, 2012+ only) or `best` (best price among the five main books).

---

## 🔧 How it works

```mermaid
flowchart LR
    A[📄 football-data.co.uk<br/>results + odds] --> C[🧹 data.py<br/>load & normalise]
    B[🎮 sofifa.com<br/>team ratings] --> C
    C --> D[⚙️ features.py + elo.py + trueskill.py<br/>Elo · TrueSkill · form · H2H · market]
    D --> E[🔁 backtest.py<br/>walk-forward by season]
    E --> F[🤖 models.py<br/>market · logistic · LightGBM ×3]
    F --> G[💰 betting.py<br/>value-betting simulator]
    G --> H[📈 metrics.py · reports.py · plots.py]
```

### 1️⃣ Data

| Source | Content | Notes |
|---|---|---|
| [football-data.co.uk](https://www.football-data.co.uk) | Results, shots, corners, cards and 1X2 odds from 5+ bookmakers | 15 seasons in `data/Spanish-League-Data/` |
| [sofifa.com](https://sofifa.com) | FIFA team ratings (overall, attack, midfield, defence, transfer budget) | Scraped with `data/Web-Scraping-FIFA/`, several snapshots per season |

Dates are parsed **day-first**, and each match is joined to the **latest FIFA snapshot published strictly before** kick-off (`merge_asof`). 🔒

<p align="center"><img src="docs/img/outcomes.png" alt="Home, draw and away share per season" width="85%"></p>

🏠 Home advantage is real: home teams win about **48%** of LaLiga matches, while draws hover around 24%.

### 2️⃣ Features

Every feature is computed **sequentially**: the value stored for a match is the one known *before* it is played.

| Family | Features | Why |
|---|---|---|
| 📈 **Elo** | Pre-match rating, difference, expected home score | Home advantage, goal-margin multiplier, regression to the mean between seasons, promoted teams start below average |
| 🎲 **TrueSkill** | μ, σ for both teams, match quality (draw likelihood) | Bayesian skill with uncertainty. Implemented from scratch (the `trueskill` package no longer installs on modern Python) and validated against the original library to < 1e-5 |
| 🔥 **Form** | Points, goal difference, goals and shots on target over the last 5 games | Short-term momentum |
| 🗓️ **Season** | Points per game, goal difference, games played | Season-to-date strength |
| 🏟️ **Venue** | Home team's home PPG, away team's away PPG | Some teams are very different home vs away |
| 🤝 **Head-to-head** | Points in the last 6 meetings, number of meetings | Matchup-specific history |
| 😴 **Rest** | Days since the previous match | Fatigue, European weeks |
| 🎮 **FIFA** | Overall, attack, midfield, defence, budget and their differences | Squad quality |
| 🏦 **Market** | Margin-free implied probabilities and the bookmaker margin | The strongest signal available |

<p align="center"><img src="docs/img/elo.png" alt="Elo ratings of Barcelona, Real Madrid, Atlético, Valencia and Sevilla" width="90%"></p>

The Elo engine captures the story of the era: Barça and Madrid's duopoly, and Atlético's rise under Simeone from 2012/13. ⚡

### 3️⃣ Models

| Model | Idea |
|---|---|
| 🏦 `market` | Bookmaker consensus: the inverse of the average odds, normalised to remove the margin. The benchmark to beat |
| 📐 `logistic` | Regularised multinomial logistic regression on the fundamentals |
| 🌳 `lgbm` | LightGBM on the fundamentals only |
| 🌳 `lgbm+market` | LightGBM on the fundamentals plus the market probabilities |
| 🧩 `lgbm_residual` | LightGBM that **starts from the market** (`init_score = log p_market`) and only learns corrections. If there's no signal, it stays on the market |

LightGBM's number of trees is chosen by early stopping on the **last training season**, so the test season is never looked at.

### 4️⃣ Walk-forward validation

```
season:   05/06  06/07  07/08  08/09  09/10  10/11  11/12  ...  19/20
          warm-up ───────────────────►  TEST
          warm-up ─────────────────────────►  TEST
          warm-up ───────────────────────────────►  TEST
                                                     ...
```

- 🔥 2005/06 only warms up the ratings.
- 🎯 Each season from 2009/10 onwards is predicted by a model trained **only on earlier seasons**, exactly as you would have used it live.
- 📏 Metrics: **log-loss** and **RPS** (ranked probability score, the standard for ordered 1X2 outcomes), plus accuracy.

### 5️⃣ Value betting

A bet is placed only when it has **positive expected value**:

$$\text{edge} = p_{\text{model}} \times \text{odds} - 1 > \text{min edge}$$

The simulator picks the outcome with the highest edge for each match and reports:

- 💵 flat-stake ROI with a **95% bootstrap confidence interval**
- 📉 maximum drawdown
- 🏦 bankroll evolution with **fractional Kelly** staking (¼ Kelly, capped at 5% per bet)
- 🧪 naive baselines: always home, always draw, always away, always favourite, always underdog

---

## 📊 Results

*Walk-forward 2009/10 → 2019/20, 4,070 out-of-sample matches.*

### 🎯 Prediction quality

<p align="center"><img src="docs/img/model_scores.png" alt="Log-loss per model" width="85%"></p>

| Model | Log-loss ↓ | RPS ↓ | Accuracy ↑ |
|---|:---:|:---:|:---:|
| 🏦 **Market** | **0.9430** | **0.1899** | **55.3%** |
| 🧩 LightGBM residual | 0.9437 | 0.1900 | 55.1% |
| 🌳 LightGBM + market | 0.9554 | 0.1923 | 54.9% |
| 🌳 LightGBM | 0.9664 | 0.1957 | 54.0% |
| 📐 Logistic regression | 0.9671 | 0.1955 | 54.0% |

### ⚖️ Calibration

<p align="center"><img src="docs/img/calibration.png" alt="Reliability diagram" width="55%"></p>

Both the market and LightGBM are **well calibrated**: when they say 60%, it happens about 60% of the time.
The model isn't broken. It just carries less information than the odds.

### 💰 Betting (Bet365 odds, edge > 3%)

| Strategy | Bets | Hit rate | ROI | 95% CI |
|---|:---:|:---:|:---:|:---:|
| 🏦 Market (Bet365 above consensus) | 193 | 15.0% | +2.6% | −31% … +38% |
| 🌳 LightGBM | 3,045 | 29.7% | −2.9% | −8.7% … +3.3% |
| 🌳 LightGBM + market | 2,752 | 30.3% | −5.0% | −11.4% … +1.5% |
| 🧩 LightGBM residual | 560 | 25.9% | −10.5% | −25.4% … +4.8% |
| 📐 Logistic regression | 3,081 | 31.5% | −5.7% | −11.3% … −0.1% |
| 🏠 *Always home* | 4,070 | 48.1% | −1.2% | |
| ⭐ *Always favourite* | 4,070 | 55.3% | −3.6% | |
| 🤝 *Always draw* | 4,070 | 24.1% | −9.4% | |

### 🔍 Does a stricter threshold help?

<p align="center"><img src="docs/img/roi_vs_edge.png" alt="ROI as a function of the minimum edge" width="85%"></p>

Even with **line shopping** (best odds of five bookmakers), ROI stays flat around zero whatever the threshold,
and the confidence band always straddles 0. Raising the threshold only means fewer bets and wider uncertainty.

---

## 🧠 Lessons learned

1. 🏦 **The market is the model to beat, not accuracy.** 55% accuracy sounds great until you notice the
   bookmakers' favourite also wins 55% of the time, and they set the prices.
2. 🔒 **Leakage is the #1 enemy.** Any feature built with information from after kick-off (a rating
   updated with the result, a squad rating published later) produces spectacular and completely fake profits.
   That's why `tests/` checks that changing a match's result never changes its own features.
3. 🗓️ **Validate like you'd trade.** Random K-fold on time series lets the model learn from the future.
   Walk-forward by season is the only honest backtest.
4. 🎰 **Optimise probabilities, not profit.** Tuning hyperparameters on backtest ROI fits noise: with
   hundreds of trials, the best one is mostly luck. Optimise log-loss, then check betting once.
5. 📏 **Always report uncertainty.** A +5% ROI over 300 bets at average odds of 4 is entirely consistent
   with zero edge. Bootstrap confidence intervals keep you honest.
6. 💡 **Value > confidence.** The question is never "who will win?" but "is the price wrong?".

---

## 🔮 Where to go next

Ideas ranked by how likely they are to find a real edge:

- [ ] 📋 **Information the market prices slowly**: confirmed line-ups, injuries, Champions League rotation, xG instead of goals
- [ ] ⏱️ **Closing line value**: bet early and measure whether you beat Pinnacle's closing price. It's far less noisy than ROI
- [ ] 🛒 **Real-time line shopping** against the market consensus
- [ ] 🌍 **Less efficient markets**: Segunda División, smaller leagues, totals and Asian handicap
- [ ] 🔄 **Fresh data**: extend the football-data and sofifa scrapers beyond 2020
- [ ] 🎛️ **Nested hyperparameter search** on log-loss (never on ROI)

---

## 🗂️ Project structure

```
Betting-System/
├── src/betting_system/
│   ├── config.py       🔧 constants only: paths, column maps, feature sets, model params, colours
│   ├── schemas.py      🧱 dataclasses only: EloParams, TrueSkillParams, Rating, BetResult
│   ├── data.py         📥 load football-data + FIFA, day-first dates, leak-free FIFA join
│   ├── elo.py          📈 Elo ratings (pre-match values)
│   ├── trueskill.py    🎲 TrueSkill 1v1, implemented from scratch
│   ├── features.py     ⚙️ form, season, venue, H2H, rest, market probabilities
│   ├── models.py       🤖 classes only: Market, Logistic, LightGBM and residual models
│   ├── backtest.py     🔁 walk-forward validation by season
│   ├── metrics.py      📏 log-loss, RPS, bootstrap ROI interval, drawdown, Kelly bankroll
│   ├── betting.py      💰 odds handling, value-betting simulator, naive baselines
│   ├── plots.py        🎨 report and README figures
│   ├── reports.py      📝 Markdown report rendering
│   └── cli.py          💻 `python -m betting_system backtest | figures | dataset`
├── tests/              🧪 one test module per source module, plus factories and fakes
├── data/
│   ├── Spanish-League-Data/   📄 raw season CSVs (football-data.co.uk)
│   └── Web-Scraping-FIFA/     🎮 sofifa scrapers + scraped team/player ratings
├── docs/img/           🖼️ figures used in this README
├── pyproject.toml      📦 package and dependencies
└── .github/workflows/  🤖 CI: runs the tests on every push
```

### 📐 Code conventions

- 🇬🇧 **Everything is in English**: identifiers, comments, docstrings, CLI output and reports.
- 🧩 **One kind of content per module.** A module holds *only* functions **or** *only* classes;
  constants live exclusively in `config.py`. Metrics go in `metrics.py`, models in `models.py`,
  dataclasses in `schemas.py`, and so on. This is enforced by `tests/test_structure.py`.
- 🔒 **No look-ahead.** Any new feature must use information available before kick-off. Add it to
  the leak test in `tests/test_features.py`.

---

## 🧪 Tests

```bash
pytest -q
```

| Test module | Guarantees |
|---|---|
| `test_features.py` | Changing a match's result never changes its own (or earlier) Elo, TrueSkill, form, season, venue or H2H features; implied probabilities sum to 1 |
| `test_data.py` | `11/09/10` is September 11, not November 9; the real data is chronological; a FIFA snapshot published on match day or later is never used |
| `test_backtest.py` | Training seasons are always strictly before the test season |
| `test_betting.py` | Picks, edges and profits are computed exactly |
| `test_metrics.py` | RPS, log-loss, drawdown, bootstrap interval and Kelly bankroll behave as expected |
| `test_elo.py`, `test_trueskill.py` | Rating systems are zero-sum, favour winners and keep draws neutral |
| `test_structure.py` | Every module holds a single kind of content and constants live in `config.py` |

Leaks are caught for real: temporarily removing the `shift(1)` in the form features makes three tests fail, and mixing classes and functions in one module fails the structure test. ✅

---

## 🙏 Acknowledgements

- 📄 Match data: [football-data.co.uk](https://www.football-data.co.uk)
- 🎮 Team ratings: [sofifa.com](https://sofifa.com)
- 📚 TrueSkill: Herbrich, Minka & Graepel, *TrueSkill™: A Bayesian Skill Rating System* (NIPS 2006)
- 🌍 Elo goal-margin multiplier: [World Football Elo Ratings](https://www.eloratings.net/about)

---

> ⚠️ **Responsible gambling.** This is an educational data-science project, not betting advice.
> Betting involves real risk of losing money, and bookmakers routinely limit accounts that win consistently.
> If gambling stops being fun, help is available. In Spain, see [jugarbien.es](https://www.jugarbien.es).
