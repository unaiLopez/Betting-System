import pandas as pd

from betting_system.data import attach_fifa, load_matches, parse_dates
from factories import make_matches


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
            "attack": 0,
            "middle": 0,
            "defense": 0,
            "budget": 0,
        }
    )
    out = attach_fifa(matches, fifa)
    # Matches are played on Sep 1, Sep 8 and Sep 15: the Sep 8 snapshot cannot be used on Sep 8.
    assert out.home_fifa_overall.tolist()[0] == 70
    assert out.away_fifa_overall.tolist()[1] == 70
    assert out.home_fifa_overall.tolist()[2] == 80
