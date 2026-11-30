import numpy as np
import pandas as pd
import pytest

from betting_system.backtest import PROB_COLS, ranked_probability_score, simulate_bets, walk_forward
from betting_system.data import attach_fifa, load_matches, parse_dates
from betting_system.features import build_features, implied_probabilities
from betting_system.ratings import Rating, TrueSkillParams, compute_elo, quality_1vs1, rate_1vs1


def make_matches(results: list[tuple[str, str, int, int]], season: str = "2010-2011") -> pd.DataFrame:
    rows = []
    for i, (home, away, hg, ag) in enumerate(results):
        res = "H" if hg > ag else "D" if hg == ag else "A"
        rows.append(
            dict(
                season=season, date=pd.Timestamp("2010-09-01") + pd.Timedelta(days=7 * i),
                home_team=home, away_team=away, home_goals=hg, away_goals=ag, result=res,
                home_shots_target=5, away_shots_target=3,
                **{f"odds_avg_{r}": o for r, o in zip("hda", (2.0, 3.4, 4.0))},
            )
        )
    df = pd.DataFrame(rows)
    df["match_id"] = np.arange(len(df))
    df["result_class"] = df.result.map({"H": 0, "D": 1, "A": 2})
    return df


def test_parse_dates_is_day_first():
    parsed = parse_dates(pd.Series(["11/09/10", "02/01/2019"]))
    assert parsed.iloc[0] == pd.Timestamp("2010-09-11")
    assert parsed.iloc[1] == pd.Timestamp("2019-01-02")


def test_real_data_is_chronological():
    matches = load_matches()
    assert matches.date.is_monotonic_increasing
    assert (matches.groupby("season").size() <= 380).all()


def test_fifa_merge_only_uses_past_snapshots():
    matches = make_matches([("A", "B", 1, 0), ("B", "A", 0, 0), ("A", "B", 2, 1)])
    fifa = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-08-30", "2010-09-08", "2011-02-22"]),
            "team": ["A", "A", "A"],
            "overall": [70, 80, 90],
            "attack": 0, "middle": 0, "defense": 0, "budget": 0,
        }
    )
    out = attach_fifa(matches, fifa)
    # partidos el 1/9, 8/9 y 15/9: la foto del 8/9 no puede usarse para el partido del 8/9
    assert out.home_fifa_overall.tolist()[0] == 70
    assert out.away_fifa_overall.tolist()[1] == 70
    assert out.home_fifa_overall.tolist()[2] == 80


@pytest.mark.parametrize("target", [0, 3, 5])
def test_features_do_not_leak_current_result(target):
    base = make_matches(
        [("A", "B", 1, 0), ("B", "C", 2, 2), ("C", "A", 0, 3), ("A", "C", 1, 1), ("B", "A", 0, 1), ("C", "B", 2, 0)]
    )
    flipped = base.copy()
    flipped.loc[target, ["home_goals", "away_goals", "result", "result_class"]] = [0, 5, "A", 2]

    cols = [
        "elo_home", "elo_away", "ts_mu_home", "ts_mu_away", "home_form_points", "away_form_points",
        "home_season_ppg", "away_venue_ppg", "home_h2h_ppg",
    ]
    a, b = build_features(base)[cols], build_features(flipped)[cols]
    pd.testing.assert_frame_equal(a.iloc[: target + 1], b.iloc[: target + 1])


def test_elo_is_zero_sum_and_favours_winner():
    df = make_matches([("A", "B", 3, 0), ("A", "B", 3, 0)])
    elo = compute_elo(df)
    assert elo.loc[0, "elo_home"] == elo.loc[0, "elo_away"] == 1500
    assert elo.loc[1, "elo_home"] > 1500 > elo.loc[1, "elo_away"]
    assert elo.loc[1, "elo_home"] + elo.loc[1, "elo_away"] == pytest.approx(3000)


def test_trueskill_properties():
    p = TrueSkillParams()
    a, b = Rating(25, 25 / 3), Rating(25, 25 / 3)
    w, lo = rate_1vs1(a, b, p=p)
    assert w.mu > 25 > lo.mu and w.sigma < a.sigma
    d1, d2 = rate_1vs1(a, b, drawn=True, p=p)
    assert d1.mu == pytest.approx(25) and d2.mu == pytest.approx(25)
    assert 0 < quality_1vs1(a, b, p) <= 1


def test_implied_probabilities_sum_to_one():
    probs, overround = implied_probabilities(pd.DataFrame({"h": [2.0], "d": [3.4], "a": [4.0]}))
    assert probs.sum(axis=1).iloc[0] == pytest.approx(1)
    assert overround.iloc[0] > 1


def test_rps_perfect_and_worst():
    y = np.array([0, 2])
    assert ranked_probability_score(y, np.eye(3)[y]) == 0
    assert ranked_probability_score(np.array([0]), np.array([[0, 0, 1.0]])) == 1


def test_walk_forward_never_trains_on_test_or_future():
    seasons = ["2005-2006", "2006-2007", "2007-2008", "2008-2009"]
    df = pd.concat([make_matches([("A", "B", 1, 0)] * 3, s) for s in seasons], ignore_index=True)
    df["match_id"] = np.arange(len(df))

    class Spy:
        name = "spy"
        seen = []

        def fit_predict(self, train, test):
            assert train.season.max() < test.season.min()
            assert not set(train.match_id) & set(test.match_id)
            self.seen.append((sorted(train.season.unique()), test.season.iloc[0]))
            return np.full((len(test), 3), 1 / 3)

    walk_forward(df, models=[Spy()], first_test_season="2007-2008")
    assert Spy.seen == [(["2006-2007"], "2007-2008"), (["2006-2007", "2007-2008"], "2008-2009")]


def test_simulate_bets_profit_arithmetic():
    matches = make_matches([("A", "B", 1, 0), ("A", "B", 0, 1), ("A", "B", 1, 1)])
    for r, o in zip("hda", (2.0, 3.4, 4.0)):
        matches[f"odds_b365_{r}"] = o
    preds = matches[["match_id", "season", "date", "home_team", "away_team", "result"]].copy()
    preds[PROB_COLS] = [[0.6, 0.2, 0.2], [0.6, 0.2, 0.2], [0.3, 0.3, 0.4]]
    res = simulate_bets(preds, matches, book="b365", min_edge=0.05)
    # partido 1 y 2: EV local = 0.2 → apuesta local; partido 3: EV visitante = 0.6
    assert res.bets.pick.tolist() == ["H", "H", "A"]
    assert res.bets.profit.tolist() == [1.0, -1.0, -1.0]
    assert res.summary["roi"] == pytest.approx(-1 / 3)
