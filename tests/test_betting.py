import pytest

from betting_system.betting import simulate_bets
from betting_system.config import PROB_COLS
from factories import make_matches


def test_simulate_bets_profit_arithmetic():
    matches = make_matches([("A", "B", 1, 0), ("A", "B", 0, 1), ("A", "B", 1, 1)])
    for result, odds in zip("hda", (2.0, 3.4, 4.0)):
        matches[f"odds_b365_{result}"] = odds
    preds = matches[["match_id", "season", "date", "home_team", "away_team", "result"]].copy()
    preds[PROB_COLS] = [[0.6, 0.2, 0.2], [0.6, 0.2, 0.2], [0.3, 0.3, 0.4]]

    result = simulate_bets(preds, matches, book="b365", min_edge=0.05)

    # Matches 1 and 2: home has EV 0.2 -> bet home. Match 3: away has EV 0.6 -> bet away.
    assert result.bets.pick.tolist() == ["H", "H", "A"]
    assert result.bets.profit.tolist() == [1.0, -1.0, -1.0]
    assert result.summary["roi"] == pytest.approx(-1 / 3)
