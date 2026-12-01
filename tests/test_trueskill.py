import pytest

from betting_system.schemas import Rating, TrueSkillParams
from betting_system.trueskill import quality_1vs1, rate_1vs1


def test_win_moves_ratings_and_reduces_uncertainty():
    params = TrueSkillParams()
    a, b = Rating(25, 25 / 3), Rating(25, 25 / 3)
    winner, loser = rate_1vs1(a, b, params=params)
    assert winner.mu > 25 > loser.mu
    assert winner.sigma < a.sigma


def test_draw_between_equals_keeps_means():
    params = TrueSkillParams()
    a, b = Rating(25, 25 / 3), Rating(25, 25 / 3)
    first, second = rate_1vs1(a, b, drawn=True, params=params)
    assert first.mu == pytest.approx(25)
    assert second.mu == pytest.approx(25)


def test_quality_is_a_probability_like_score():
    a, b = Rating(25, 25 / 3), Rating(25, 25 / 3)
    assert 0 < quality_1vs1(a, b) <= 1
    assert quality_1vs1(a, Rating(5, 25 / 3)) < quality_1vs1(a, b)
