"""Regression tests for the data manifest: it must describe the input files as they finally are.

The bug these guard against: the manifest was written before the injury report was loaded, so on an empty
cache it left that file out, and after a refresh it recorded the old copy's hash and row count.

Nothing here touches the network or the real data/raw/ folder: the tests use a temporary folder and a
stand-in for the injury download.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis as A   # noqa: E402

INJ = f"injuries_{A.SEASON}.parquet"
USUAL, BACKUP = "Usual Starter", "Backup Passer"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def injuries(n_rows: int) -> pd.DataFrame:
    """An injury report with n_rows rows; the first says why the usual starter missed the week-20 game."""
    return pd.DataFrame({
        "game_type": ["POST"] * n_rows, "week": [20] * n_rows, "team": [A.TEAM] * n_rows,
        "full_name": [USUAL] + [f"Player {i}" for i in range(1, n_rows)],
        "report_status": ["Out"] * n_rows, "report_primary_injury": ["Ankle"] * n_rows,
        "extra_column_the_loader_drops": range(n_rows),
    })


class FakeDownload:
    """Stands in for nflreadpy's load_injuries: counts calls and returns a frame with a known row count."""

    def __init__(self, n_rows: int):
        self.n_rows, self.calls = n_rows, 0

    def __call__(self, season):
        self.calls += 1
        frame = injuries(self.n_rows)
        return type("Table", (), {"to_pandas": lambda self_: frame})()


def schedule() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three regular-season games with the usual starter, then a playoff game the backup started."""
    sched = pd.DataFrame({
        "season": [A.SEASON] * 4, "game_id": ["g1", "g2", "g3", "p1"], "game_type": ["REG"] * 3 + ["DIV"],
        "week": [1, 2, 3, 20], "home_team": [A.TEAM] * 4, "away_team": ["AAA", "BBB", "CCC", "DDD"],
        "home_qb_name": [USUAL] * 3 + [BACKUP], "away_qb_name": ["x"] * 4,
    })
    return sched, sched[sched.game_id == "p1"]


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name) / "raw"
        self.raw.mkdir()
        self.saved = (A.RAW, A.CACHED_ONLY, A.nfl.load_injuries, set(A.LOADED), A.MANIFEST_BUILT)
        A.RAW, A.CACHED_ONLY, A.MANIFEST_BUILT = self.raw, False, False
        A.LOADED.clear()
        self.sched, self.po = schedule()

    def tearDown(self):
        A.RAW, A.CACHED_ONLY, A.nfl.load_injuries, loaded, A.MANIFEST_BUILT = self.saved
        A.LOADED.clear()
        A.LOADED.update(loaded)
        self.tmp.cleanup()

    def entry(self, manifest: dict) -> dict:
        found = [f for f in manifest["files"] if f["file"] == INJ]
        self.assertEqual(len(found), 1, f"{INJ} should be in the manifest exactly once")
        return found[0]

    def test_empty_cache(self):
        """With nothing saved, the injury file is downloaded first and then recorded as it is on disk."""
        A.nfl.load_injuries = download = FakeDownload(5)
        notes = A.playoff_qb_notes(self.sched, self.po, refresh=False)
        entry = self.entry(A.data_manifest())
        self.assertEqual(download.calls, 1)
        self.assertEqual(entry["rows"], 5)
        self.assertEqual(entry["sha256"], sha256(self.raw / INJ))
        self.assertEqual(entry["bytes"], (self.raw / INJ).stat().st_size)
        self.assertIsNotNone(entry["downloaded"], "a fresh download should have its time logged")
        self.assertIn(f"{BACKUP} started at quarterback in place of {USUAL}", notes["p1"])
        self.assertIn("listed as out on the injury report (ankle)", notes["p1"])

    def test_refreshed_injury_file(self):
        """After a refresh, the manifest has the new file's hash and row count, not the old copy's."""
        injuries(2).drop(columns="extra_column_the_loader_drops").to_parquet(self.raw / INJ, index=False)
        old_hash = sha256(self.raw / INJ)
        A.nfl.load_injuries = download = FakeDownload(7)
        A.playoff_qb_notes(self.sched, self.po, refresh=True)
        entry = self.entry(A.data_manifest())
        self.assertEqual(download.calls, 1)
        self.assertEqual(entry["rows"], 7)
        self.assertEqual(entry["sha256"], sha256(self.raw / INJ))
        self.assertNotEqual(entry["sha256"], old_hash)

    def test_saved_file_is_reused_without_a_download(self):
        """Without --refresh a saved injury file is read as it is, and that copy is what the manifest records."""
        injuries(3).drop(columns="extra_column_the_loader_drops").to_parquet(self.raw / INJ, index=False)
        old_hash = sha256(self.raw / INJ)
        A.nfl.load_injuries = download = FakeDownload(9)
        A.playoff_qb_notes(self.sched, self.po, refresh=False)
        entry = self.entry(A.data_manifest())
        self.assertEqual(download.calls, 0)
        self.assertEqual((entry["rows"], entry["sha256"]), (3, old_hash))

    def test_loading_after_the_manifest_is_refused(self):
        """The old order (manifest first, injuries second) now stops instead of changing a file behind the manifest."""
        for refresh, seed_rows in ((False, None), (True, 2)):   # an empty cache, then a refresh of a saved file
            with self.subTest(refresh=refresh):
                A.LOADED.clear()
                A.MANIFEST_BUILT = False
                (self.raw / INJ).unlink(missing_ok=True)
                if seed_rows:
                    injuries(seed_rows).to_parquet(self.raw / INJ, index=False)
                before = sha256(self.raw / INJ) if seed_rows else None
                A.nfl.load_injuries = download = FakeDownload(7)
                manifest = A.data_manifest()
                self.assertEqual(manifest["files"], [])
                with self.assertRaises(RuntimeError):
                    A.playoff_qb_notes(self.sched, self.po, refresh=refresh)
                self.assertEqual(download.calls, 0)
                self.assertEqual(sha256(self.raw / INJ) if (self.raw / INJ).exists() else None, before)

    def test_manifest_lists_only_files_this_run_loaded(self):
        """A stray file in data/raw/ that the analysis never read is not claimed as an input."""
        pd.DataFrame({"a": [1]}).to_parquet(self.raw / "left_over.parquet", index=False)
        A.nfl.load_injuries = FakeDownload(4)
        A.playoff_qb_notes(self.sched, self.po, refresh=False)
        self.assertEqual([f["file"] for f in A.data_manifest()["files"]], [INJ])

    def test_main_loads_every_input_before_the_manifest(self):
        """In main(), every step that reads a raw file comes before data_manifest()."""
        src = inspect.getsource(A.main)
        at = src.index("data_manifest()")
        for loader in ("load_all(", "load_meter_plays(", "playoff_qb_notes("):
            self.assertIn(loader, src)
            self.assertLess(src.rindex(loader), at, f"{loader} is called after the manifest is written")


if __name__ == "__main__":
    unittest.main()
