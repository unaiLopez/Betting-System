import pandas as pd
import pytest

from betting_system.features import build_features, implied_probabilities
from factories import make_matches

LEAK_CHECKED_COLUMNS = [
    "elo_home", "elo_away", "ts_mu_home", "ts_mu_away", "home_form_points", "away_form_points",
    "home_season_ppg", "away_venue_ppg", "home_h2h_ppg",
]


@pytest.mark.parametrize("target", [0, 3, 5])
def test_features_do_not_leak_current_result(target):
    base = make_matches(
        [("A", "B", 1, 0), ("B", "C", 2, 2), ("C", "A", 0, 3), ("A", "C", 1, 1), ("B", "A", 0, 1), ("C", "B", 2, 0)]
    )
    flipped = base.copy()
    flipped.loc[target, ["home_goals", "away_goals", "result", "result_class"]] = [0, 5, "A", 2]

    original = build_features(base)[LEAK_CHECKED_COLUMNS]
    modified = build_features(flipped)[LEAK_CHECKED_COLUMNS]
    # Changing the result of match ``target`` must not alter its own features or any earlier ones.
    pd.testing.assert_frame_equal(original.iloc[: target + 1], modified.iloc[: target + 1])


def test_implied_probabilities_sum_to_one():
    probs, overround = implied_probabilities(pd.DataFrame({"h": [2.0], "d": [3.4], "a": [4.0]}))
    assert probs.sum(axis=1).iloc[0] == pytest.approx(1)
    assert overround.iloc[0] > 1
