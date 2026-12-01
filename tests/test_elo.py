import pytest

from betting_system.elo import compute_elo, expected_score, goal_multiplier
from factories import make_matches


def test_elo_is_zero_sum_and_favours_winner():
    elo = compute_elo(make_matches([("A", "B", 3, 0), ("A", "B", 3, 0)]))
    assert elo.loc[0, "elo_home"] == elo.loc[0, "elo_away"] == 1500
    assert elo.loc[1, "elo_home"] > 1500 > elo.loc[1, "elo_away"]
    assert elo.loc[1, "elo_home"] + elo.loc[1, "elo_away"] == pytest.approx(3000)


def test_goal_multiplier_grows_with_margin():
    assert goal_multiplier(0) == goal_multiplier(1) == 1.0
    assert goal_multiplier(2) == 1.5
    assert goal_multiplier(-4) == goal_multiplier(4) == pytest.approx(15 / 8)


def test_expected_score_with_home_advantage():
    assert expected_score(1500, 1500, 0) == pytest.approx(0.5)
    assert expected_score(1500, 1500, 60) > 0.5
