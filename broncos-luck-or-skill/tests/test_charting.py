"""Tests for the charting check: a game FTN hasn't charted yet must never pass as a game with no luck in it.

The problem these guard against: play-by-play arrives before the charting, and the luck measure quietly skips
passes with no charting, so a new Denver game showed zero interception luck until the charting came in.

Nothing here touches the network or data/raw/.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import inspect
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis as A   # noqa: E402

DEN, OTHER, FUTURE = "den_game", "other_game", "future_game"
N = 20   # passes per game


def data(charted: dict[str, int], with_plays=(DEN, OTHER)):
    """Two finished games and one still to play; `charted` says how many of each game's passes FTN has done."""
    sched = pd.DataFrame({
        "season": [A.LIVE] * 3, "game_id": [DEN, OTHER, FUTURE],
        "home_team": ["AAA", "BBB", A.TEAM], "away_team": [A.TEAM, "CCC", "DDD"],
        "home_score": [20, 10, np.nan], "away_score": [24, 13, np.nan],
    })
    pbp = pd.DataFrame([
        {"season": A.LIVE, "game_id": g, "play_id": float(i), "pass_attempt": 1, "sack": 0, "play_type": "pass",
         "penalty": 0} for g in with_plays for i in range(N)])
    ftn = pd.DataFrame([(g, i) for g, n in charted.items() for i in range(n)],
                       columns=["nflverse_game_id", "nflverse_play_id"])
    return sched, pbp, ftn


def run(*args) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        A.check_charting(*args)
    return out.getvalue()


class ChartingTests(unittest.TestCase):
    def test_everything_charted_is_silent(self):
        """All finished games charted: no message, and a game not played yet is not reported."""
        self.assertEqual(run(*data({DEN: N, OTHER: N})), "")

    def test_denver_uncharted_stops(self):
        with self.assertRaises(SystemExit) as stop:
            run(*data({OTHER: N}))
        self.assertIn(DEN, str(stop.exception))
        self.assertNotIn(OTHER, str(stop.exception))

    def test_denver_half_charted_stops(self):
        with self.assertRaises(SystemExit) as stop:
            run(*data({DEN: N // 2, OTHER: N}))
        self.assertIn("50% of passes charted", str(stop.exception))

    def test_a_few_uncharted_passes_are_normal(self):
        self.assertEqual(run(*data({DEN: N - 1, OTHER: N})), "")

    def test_other_teams_game_only_warns(self):
        out = run(*data({DEN: N}))
        self.assertIn("WARNING", out)
        self.assertIn(OTHER, out)

    def test_finished_game_with_no_plays_stops(self):
        """The final score can arrive before the plays do; that is missing data too."""
        with self.assertRaises(SystemExit):
            run(*data({OTHER: N}, with_plays=(OTHER,)))

    def test_main_checks_before_calculating(self):
        """In main(), the check comes straight after loading, before any result is worked out or written."""
        src = inspect.getsource(A.main)
        self.assertLess(src.index("load_all("), src.index("check_charting("))
        self.assertLess(src.index("check_charting("), src.index("team_games("))


if __name__ == "__main__":
    unittest.main()
