import numpy as np
import pandas as pd

from betting_system.backtest import walk_forward
from factories import make_matches
from fakes import SpyModel


def test_walk_forward_never_trains_on_test_or_future():
    seasons = ["2005-2006", "2006-2007", "2007-2008", "2008-2009"]
    df = pd.concat([make_matches([("A", "B", 1, 0)] * 3, s) for s in seasons], ignore_index=True)
    df["match_id"] = np.arange(len(df))

    spy = SpyModel()
    walk_forward(df, models=[spy], first_test_season="2007-2008")

    # 2005-2006 only warms up the ratings, so it is never used for training.
    assert spy.calls == [(["2006-2007"], "2007-2008"), (["2006-2007", "2007-2008"], "2008-2009")]
