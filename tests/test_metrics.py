import numpy as np
import pytest

from betting_system.metrics import (
    bootstrap_roi_interval,
    kelly_bankroll,
    log_loss,
    max_drawdown,
    ranked_probability_score,
)


def test_rps_perfect_and_worst():
    y = np.array([0, 2])
    assert ranked_probability_score(y, np.eye(3)[y]) == 0
    assert ranked_probability_score(np.array([0]), np.array([[0, 0, 1.0]])) == 1


def test_log_loss_of_uniform_forecast():
    y = np.array([0, 1, 2])
    assert log_loss(y, np.full((3, 3), 1 / 3)) == pytest.approx(np.log(3))


def test_max_drawdown():
    # Equity: 1, 0, -1, 0 -> peak 1, trough -1
    assert max_drawdown(np.array([1.0, -1.0, -1.0, 1.0])) == pytest.approx(2.0)


def test_bootstrap_interval_contains_mean_and_is_ordered():
    profits = np.array([1.0, -1.0, -1.0, 2.0, -1.0, -1.0, 3.0, -1.0])
    low, high, p_value = bootstrap_roi_interval(profits, n_bootstrap=500)
    assert low <= profits.mean() <= high
    assert 0 <= p_value <= 1


def test_kelly_bankroll_grows_on_a_win_and_shrinks_on_a_loss():
    bankroll = kelly_bankroll(
        np.array([1.0, -1.0]), edges=np.array([0.1, 0.1]), odds=np.array([2.0, 2.0]), fraction=0.5, max_stake=0.2
    )
    assert bankroll[0] > 1  # the first bet wins
    assert bankroll[1] < bankroll[0]  # the second one loses
