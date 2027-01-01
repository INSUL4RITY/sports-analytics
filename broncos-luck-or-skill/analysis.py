"""Broncos 2025: luck or skill?

Reproduces every number, table, chart and the web page for this project from
public nflverse data (via the nflreadpy package).

    python analysis.py            # uses cached data in data/raw/ when present
    python analysis.py --refresh  # re-downloads everything
    python analysis.py --cached   # never downloads: rebuilds from the files already saved (used for corrections,
                                  # so a changed number comes from the fix and not from newer data). Stops with
                                  # an error if a saved file is missing; cannot be combined with --refresh.

Outputs:
    outputs/*.csv                         tables behind every finding
    outputs/findings.json                 every headline number
    outputs/manifests/*.json              the exact input files behind each release (SHA-256, rows, save times)
    figures/*.png                         charts (also copied to the web page)
    README.md (findings section)          rewritten between FINDINGS markers
    ../docs/broncos-luck-or-skill/        the GitHub Pages web page
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
import zlib
from importlib import metadata
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
SITE = ROOT.parent / "docs" / "broncos-luck-or-skill"

AUTHOR = "Craig Fernandes"
TEAM = "DEN"
SEASON = 2025                    # the season under the microscope
LIVE = 2026                      # the follow-up season (in progress)
ASKED_WEEK = 6                   # the original question's 2026 figures were "so far" as of this week
# Pre-registered 2026 test, written on 16 Nov 2026 (Denver's bye week), before any game it judges was played.
# These values are frozen: changing them after the games would defeat the point of writing them down first.
PREREG = {
    "written": "16 Nov 2026",
    "from_week": 11,      # only one-score games from week 11 on count; weeks 1-9 were already known
    "p": 0.52,            # yardstick: Denver's expected close-game win rate from 2026 efficiency after week 9 (51.9%)
    "alpha": 0.10,        # "unusual" = a record a 52% team would reach less than 10% of the time
    "luck_max": 0.5,      # ...and chance plays explain less than half a win of it
    "min_games": 4,       # fewer close games than this is too few to judge
}
# Correction published after an outside review. "before" figures are frozen exactly as first published, and "after"
# figures as they stood on the correction date, so the record of what changed never moves with later data.
CORRECTION = {
    "date": "18 Dec 2026",
    "closemodels_before": [   # the section 8 table as first published
        ("Actual", "11", "85%", "", ""),
        ("Coin flip", "6.5", "50%", "1.1%", "0.693"),
        ("Season efficiency only", "7.5", "58%", "4.2%", ""),
        ("A. Full-season efficiency of both teams + home", "8.3", "64%", "8.9%", "0.662"),
        ("B. Pregame strength (2024 efficiency) + home", "7.2", "55%", "2.7%", "0.687"),
        ("C. B + 2024 late-game QB play and 4th-quarter defence", "7.0", "54%", "2.1%", "0.687"),
    ],
    "closemodels_change": {"A": ("8.3", "8.0"), "B": ("7.2", "7.0"), "C": ("7.0", "6.8")},   # expected wins of 13
    "closemodels_range": ("7.0–8.3", "6.8–8.0"),
    "sim_mean": ("11.6", "11.7"), "sim_p14": ("14.5%", "14.7%"),
    "os_games": ("4,060", "2,030"),
}
# A second outside review (19 Dec 2026) changed wording and added checks; no published figure changed.
REVISION = {
    "date": "19 Dec 2026",
    "verdict_before": ("A good team that won more close games than it can expect to repeat: about 11 wins of "
                       "quality, plus about 3 from late-game results that history says don't carry over."),
}
# nflverse rebuilt its EP/EPA and WP models in December 2026. From the week 13 update (8 Dec) the page compared 2026 on
# the new models with 2010-2025 on the old ones, so on this date every season moved to the new version. Both columns
# are frozen: "before" as published on 22 Dec, "after" the same week-15 build with only the play-by-play version changed.
DATA_UPDATE = {
    "date": "29 Dec 2026", "mixed_from": "8 Dec 2026", "last_release": "22 Dec 2026", "commit": "b0fbbb7",
    "epa_wins": ("11.0", "10.9"), "drop": ("0.060", "0.044"),
    "rows": [
        ("Expected wins from efficiency, 2025", "11.0", "10.9"),
        ("Net EPA per play, 2025", "+0.097 (#6)", "+0.081 (#6)"),
        ("Net EPA per play, 2024", "+0.108 (#8)", "+0.091 (#8)"),
        ("EPA rank 2025, offence / defence", "#13 / #8", "#14 / #7"),
        ("14 or more wins in the season simulation", "14.7%", "14.2%"),
        ("11-2 or better at Denver's expected rate", "4.2%", "4.0%"),
        ("Team-seasons beating their estimate by as much", "7 of 320 (2.2%)", "6 of 320 (1.9%)"),
        ("Q4/OT EPA in the 11 close wins, defence / offence", "+26.1 / +21.6", "+18.4 / +20.5"),
        ("Special teams and kicks EPA in the 11 close wins", "-6.1", "+1.6"),
        ("Late EPA per close win, 2025", "+4.3", "+3.5"),
        ("Chance-play luck, 2025 (wins)", "-0.75 (#25)", "-0.78 (#26)"),
        ("Chance-play luck, 2024 (wins)", "+1.44 (#4)", "+1.64 (#4)"),
        ("Fall in net EPA per play, 2025 to 2026 (week 15)", "0.060", "0.044"),
        ("Q4/OT net EPA per play, 2025 to 2026 (week 15)", "+0.218 to +0.181", "+0.179 to +0.181"),
        ("Chance-play luck, 2026 to week 15 (wins)", "+0.78 (#4)", "+0.87 (#3)"),
    ],
}
ONE_SCORE = 8                    # a one-score game is decided by 8 points or fewer
PYTH_EXP = 2.37                  # standard NFL Pythagorean exponent
HIST_FIRST = 2002                # first season of the 32-team era
FIT = range(2010, 2025)          # seasons used to fit every model (Denver 2025 is never used to fit them)
CACHED_ONLY = False              # set by --cached: use the saved data files as they are
PBP_FIRST = 2010
FTN_FIRST = 2022                 # FTN charting (interception-worthy throws) starts in 2022
MIN_CHARTED = 0.90               # share of a game's passes FTN must have charted (lowest in 2022-2025: 95.6%)
WP_TRAIN = range(2016, 2025)     # seasons used to train the win-probability stand-in model
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}   # relocated teams keep one code
N_SIMS = 20_000
SEED = 2025                      # every simulation uses its own generator from this seed

PBP_COLS = [
    "game_id", "play_id", "season", "season_type", "week", "home_team", "away_team",
    "posteam", "defteam", "posteam_type", "qtr", "down", "ydstogo", "yardline_100",
    "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining",
    "score_differential", "posteam_score", "defteam_score",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining", "home_opening_kickoff",
    "play_type", "desc", "yards_gained", "air_yards", "pass", "rush", "qb_dropback",
    "pass_attempt", "sack", "special_teams_play", "epa", "wp", "wpa", "home_wp", "away_wp",
    "home_wp_post", "away_wp_post", "interception", "fumble", "fumble_lost",
    "fumble_out_of_bounds", "fumbled_1_team", "fumble_recovery_1_team",
    "field_goal_attempt", "field_goal_result", "kick_distance", "extra_point_attempt",
    "extra_point_result", "fourth_down_converted", "fourth_down_failed", "touchdown",
    "td_team", "sp", "qb_kneel", "qb_spike", "penalty",
    "success", "qb_hit", "fixed_drive", "fixed_drive_result", "third_down_converted", "third_down_failed",
]


# ---------------------------------------------------------------------------
# Data loading (cached as slim parquet files in data/raw/, which git ignores)
# ---------------------------------------------------------------------------
DOWNLOAD_LOG = "_downloads.json"   # in data/raw/: when each file was fetched (kept from 19 Dec 2026 onward)
UTC = "%Y-%m-%dT%H:%M:%SZ"
LOADED: set[str] = set()           # every raw file this run has read or downloaded
MANIFEST_BUILT = False             # once True, loading another input is an error (it would be missing from,
                                   # or newer than, the manifest that describes this release)


def cached(name: str, loader, refresh: bool, max_age_hours: float | None = None) -> pd.DataFrame:
    path = RAW / f"{name}.parquet"
    if MANIFEST_BUILT:
        raise RuntimeError(f"data/raw/{path.name} was requested after the data manifest was written. "
                           "Load every input before calling data_manifest().")
    LOADED.add(path.name)
    if CACHED_ONLY:   # never download: a missing file is an error, not a reason to fetch newer data
        if not path.exists():
            raise SystemExit(f"--cached: data/raw/{path.name} is missing, so the saved data set is incomplete. "
                             "Nothing was downloaded. Run without --cached to fetch it.")
        return pd.read_parquet(path)
    fresh = path.exists() and (
        max_age_hours is None or time.time() - path.stat().st_mtime < max_age_hours * 3600
    )
    if fresh and not refresh:
        return pd.read_parquet(path)
    df = loader()
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log_path = RAW / DOWNLOAD_LOG
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log[path.name] = time.strftime(UTC, time.gmtime())
    log_path.write_text(json.dumps(log, indent=1, sort_keys=True))
    return df


def data_manifest() -> dict:
    """What a release was built from: each raw file's SHA-256, row count and save time, and the package versions.

    Lists the files this run loaded, as they are on disk now, so call it after every input has been loaded.
    From then on cached() refuses to load anything else, so the manifest can't go out of date within a run.

    "saved" is the file's last-write time on disk, which for these cache files is when they were downloaded;
    "downloaded" is the time logged at the download itself (empty for files fetched before the log existed)."""
    import pyarrow.parquet as pq
    global MANIFEST_BUILT
    MANIFEST_BUILT = True
    log_path = RAW / DOWNLOAD_LOG
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    files = []
    for path in sorted(RAW / name for name in LOADED):
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        files.append({"file": path.name, "rows": int(pq.ParquetFile(path).metadata.num_rows),
                      "bytes": path.stat().st_size, "sha256": h.hexdigest(),
                      "saved": time.strftime(UTC, time.gmtime(path.stat().st_mtime)),
                      "downloaded": log.get(path.name)})
    reqs = [ln.split("==")[0].strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    return {"python": platform.python_version(), "packages": {r: metadata.version(r) for r in reqs}, "files": files}


def load_all(refresh: bool):
    live_age = 12  # the live season changes weekly, so re-download it twice a day
    sched = cached(
        "schedules",
        lambda: nfl.load_schedules(list(range(HIST_FIRST, LIVE + 1))).to_pandas(),
        refresh, live_age,
    )
    pbp = []
    for s in range(PBP_FIRST, LIVE + 1):
        load = lambda s=s: nfl.load_pbp(s).to_pandas()[PBP_COLS]   # noqa: E731
        df = cached(f"pbp_{s}", load, refresh, live_age if s == LIVE else None)
        if not set(PBP_COLS) <= set(df.columns):   # cache made before a column was added
            if CACHED_ONLY:
                raise SystemExit(f"--cached: data/raw/pbp_{s}.parquet lacks columns this version needs "
                                 f"({', '.join(sorted(set(PBP_COLS) - set(df.columns)))}). Nothing was downloaded.")
            df = cached(f"pbp_{s}", load, True)
        pbp.append(df)
        print(f"  play-by-play {s} loaded", end="\r")
    print()
    pbp = pd.concat(pbp, ignore_index=True)
    ftn = pd.concat([
        cached(
            f"ftn_{s}",
            lambda s=s: nfl.load_ftn_charting(s).to_pandas()[
                ["nflverse_game_id", "nflverse_play_id", "is_interception_worthy"]],
            refresh, live_age if s == LIVE else None,
        )
        for s in range(FTN_FIRST, LIVE + 1)
    ], ignore_index=True)
    for col in ["home_team", "away_team"]:
        sched[col] = sched[col].replace(FRANCHISE)
    for col in ["home_team", "away_team", "posteam", "defteam", "fumbled_1_team",
                "fumble_recovery_1_team", "td_team"]:
        pbp[col] = pbp[col].replace(FRANCHISE)
    return sched, pbp, ftn


def charting_gaps(sched: pd.DataFrame, pbp: pd.DataFrame, ftn: pd.DataFrame) -> pd.Series:
    """This season's finished games that FTN hasn't (fully) charted yet: game_id -> share of passes charted.

    Charting can arrive a couple of days after the plays do. Until then the luck measure has no throws to
    judge in that game, so its interceptions would pass as zero luck instead of as missing."""
    done = sched[(sched.season == LIVE) & sched.home_score.notna() & sched.away_score.notna()].game_id
    throws = pbp[(pbp.season == LIVE) & (pbp.pass_attempt == 1) & (pbp.sack != 1)
                 & (pbp.play_type == "pass") & (pbp.penalty != 1)]
    charted = set(zip(ftn.nflverse_game_id, ftn.nflverse_play_id.astype(float)))
    hit = pd.Series([key in charted for key in zip(throws.game_id, throws.play_id.astype(float))],
                    index=throws.index, dtype=float)
    share = hit.groupby(throws.game_id).mean().reindex(done, fill_value=0.0)   # no plays at all counts as 0
    return share[share < MIN_CHARTED]


def check_charting(sched: pd.DataFrame, pbp: pd.DataFrame, ftn: pd.DataFrame) -> None:
    """Stop if a Denver game is missing its charting; only warn if it's another team's game."""
    gaps = charting_gaps(sched, pbp, ftn)
    if gaps.empty:
        return
    teams = sched.drop_duplicates("game_id").set_index("game_id").loc[gaps.index]
    ours = ((teams.home_team == TEAM) | (teams.away_team == TEAM)).to_numpy()

    def names(g):
        return ", ".join(f"{k} ({v:.0%} of passes charted)" for k, v in g.items())

    if (~ours).any():
        print(f"WARNING: charting missing for {names(gaps[~ours])}. "
              f"{TEAM}'s luck rank could move slightly once it arrives.")
    if ours.any():
        raise SystemExit(f"Stopped: charting missing for {names(gaps[ours])}, so its interception luck would wrongly "
                         "count as zero. No results were changed. Charting usually arrives within about two days; "
                         f"then delete data/raw/ftn_{LIVE}.parquet and run again to fetch it.")


# ---------------------------------------------------------------------------
# Game- and season-level tables from scores
# ---------------------------------------------------------------------------
def team_games(sched: pd.DataFrame) -> pd.DataFrame:
    """One row per team per completed game."""
    g = sched.dropna(subset=["home_score", "away_score"])
    cols = ["game_id", "season", "game_type", "week", "gameday", "overtime"]
    neutral = (g.location == "Neutral").values   # London, Mexico City, etc.: the listed home team has no home edge
    home = g[cols].assign(team=g.home_team, opp=g.away_team, home=1, neutral=neutral,
                          pf=g.home_score, pa=g.away_score)
    away = g[cols].assign(team=g.away_team, opp=g.home_team, home=0, neutral=neutral,
                          pf=g.away_score, pa=g.home_score)
    tg = pd.concat([home, away], ignore_index=True)
    tg["site"] = np.where(tg.neutral, 0.0, np.where(tg.home == 1, 1.0, -1.0))   # +1 home, -1 away, 0 neutral
    tg["margin"] = tg.pf - tg.pa
    tg["win"] = np.select([tg.margin > 0, tg.margin < 0], [1.0, 0.0], 0.5)  # ties = half a win
    tg["one_score"] = tg.margin.abs() <= ONE_SCORE
    return tg


def team_seasons(tg: pd.DataFrame) -> pd.DataFrame:
    reg = tg[tg.game_type == "REG"]
    ts = reg.groupby(["team", "season"]).agg(
        games=("win", "size"), wins=("win", "sum"), pf=("pf", "sum"), pa=("pa", "sum"))
    close = reg[reg.one_score].groupby(["team", "season"]).agg(
        os_games=("win", "size"), os_wins=("win", "sum"))
    ts = ts.join(close).fillna({"os_games": 0, "os_wins": 0}).reset_index()
    ts["win_pct"] = ts.wins / ts.games
    ts["os_win_pct"] = ts.os_wins / ts.os_games.replace(0, np.nan)
    ts["pyth_pct"] = ts.pf ** PYTH_EXP / (ts.pf ** PYTH_EXP + ts.pa ** PYTH_EXP)
    ts["pyth_wins"] = ts.pyth_pct * ts.games
    return ts


def record(w: float, g: int) -> str:
    losses = g - w
    ties = 0
    if w % 1:  # a tie shows up as half a win
        ties, w, losses = 1, w - 0.5, losses - 0.5
    return f"{int(w)}-{int(losses)}" + (f"-{ties}" if ties else "")


# ---------------------------------------------------------------------------
# Play-by-play building blocks
# ---------------------------------------------------------------------------
def scrimmage(pbp: pd.DataFrame) -> pd.DataFrame:
    """Standard nflverse filter for offensive plays: passes and runs with an EPA value."""
    return pbp[((pbp["pass"] == 1) | (pbp["rush"] == 1)) & pbp.epa.notna()]


def epa_team_seasons(pbp: pd.DataFrame) -> pd.DataFrame:
    s = scrimmage(pbp[pbp.season_type == "REG"])
    off = s.groupby(["posteam", "season"]).epa.mean().rename("off_epa")
    dfn = s.groupby(["defteam", "season"]).epa.mean().rename("def_epa")
    off.index.names = dfn.index.names = ["team", "season"]
    out = pd.concat([off, dfn], axis=1).reset_index()
    out["net_epa"] = out.off_epa - out.def_epa
    return out


def ols(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """Weighted least squares line. Returns intercept, slope, R-squared."""
    w = np.ones_like(x) if w is None else w
    X = np.column_stack([np.ones_like(x), x])
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    resid = y - X @ beta
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * resid ** 2) / np.sum(w * (y - ybar) ** 2)
    return float(beta[0]), float(beta[1]), float(r2)


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def den_wp(df: pd.DataFrame, team: str = TEAM, post: bool = False) -> pd.Series:
    h, a = ("home_wp_post", "away_wp_post") if post else ("home_wp", "away_wp")
    return np.where(df.home_team == team, df[h], df[a])


def ot_untied(df: pd.DataFrame) -> pd.Series:
    """Overtime snaps where the score is no longer level (one team has already scored)."""
    return (df.qtr >= 5) & (df.score_differential.fillna(1) != 0)


def wp_reliable(df: pd.DataFrame):
    """Which rows have a usable nflverse win probability, before and after the play.

    Overtime rows after a team has scored are left out, and so is the 'after' value of an overtime score that
    doesn't end the game. The rule was set when nflverse's model predated the overtime rule that gives both teams
    the ball (it showed a team at 8% while leading by 7). Its December 2026 model fixes that. The rule is kept so
    the method stays the same, and because the stand-in model used for chance plays still doesn't know the rule.
    """
    ot = df.qtr >= 5
    pre_ok = ~ot_untied(df)
    game_over = df.home_wp_post.isin([0.0, 1.0])
    post_ok = pre_ok & (~ot | (df.sp != 1) | game_over)
    return pre_ok, post_ok


def elapsed_seconds(df: pd.DataFrame) -> pd.Series:
    reg = (df.qtr.clip(upper=4) - 1) * 900 + (900 - df.quarter_seconds_remaining)
    ot = 3600 + (600 - df.quarter_seconds_remaining)
    return np.where(df.qtr >= 5, ot, reg)


# ---------------------------------------------------------------------------
# 1. Expected wins vs actual
# ---------------------------------------------------------------------------
def expected_wins(ts: pd.DataFrame, epa: pd.DataFrame):
    m = ts.merge(epa, on=["team", "season"])
    fit = m[m.season.isin(FIT)]
    a, b, r2 = ols(fit.net_epa.values, fit.win_pct.values)
    m["epa_wins"] = (a + b * m.net_epa) * m.games
    # Expected one-score win % for a team of this efficiency (weighted by close games played)
    fo = fit[fit.os_games > 0]
    a2, b2, r2_os = ols(fo.net_epa.values, fo.os_win_pct.values, fo.os_games.values)
    m["exp_os_pct"] = a2 + b2 * m.net_epa
    cur = m[m.season == SEASON].copy()
    cur["wins_over_pyth"] = cur.wins - cur.pyth_wins
    cur["wins_over_epa"] = cur.wins - cur.epa_wins
    cur["os_wins_over_exp"] = cur.os_wins - cur.exp_os_pct * cur.os_games
    models = {
        "epa_win_model": {"intercept": a, "slope": b, "r2": r2, "n": len(fit)},
        # every one-score game appears in two team-seasons, so team appearances = 2 x games
        "epa_os_model": {"intercept": a2, "slope": b2, "r2": r2_os, "n": len(fo),
                         "team_games": int(fo.os_games.sum())},
    }
    return m, cur.sort_values("wins_over_epa", ascending=False), models


def pyth_exponent_check(ts: pd.DataFrame, den: pd.Series) -> dict:
    """Does the standard 2.37 exponent fit recent seasons? Try 1.5-3.5 on the model-fitting seasons."""
    fit = ts[ts.season.isin(FIT)]

    def rmse_wins(k):  # typical miss, in wins per 17 games
        p = fit.pf ** k / (fit.pf ** k + fit.pa ** k)
        return float(np.sqrt(np.mean((p - fit.win_pct) ** 2)) * 17)

    def den_wins(k):
        return float(den.games * den.pf ** k / (den.pf ** k + den.pa ** k))

    ks = np.round(np.arange(1.5, 3.501, 0.01), 2)
    errs = [rmse_wins(k) for k in ks]
    best = float(ks[int(np.argmin(errs))])
    return {"best": best, "rmse_best": min(errs), "rmse_std": rmse_wins(PYTH_EXP), "n": len(fit),
            "den_best": den_wins(best), "den_2": den_wins(2.0), "den_3": den_wins(3.0)}


# ---------------------------------------------------------------------------
# 2. History: teams with 9+ one-score wins, and what happened next
# ---------------------------------------------------------------------------
def history(ts: pd.DataFrame):
    nxt = ts[["team", "season", "os_games", "os_wins", "os_win_pct", "wins", "games"]].copy()
    nxt["season"] -= 1
    pairs = ts.merge(nxt, on=["team", "season"], suffixes=("", "_next"))
    pairs = pairs[pairs.season.between(HIST_FIRST, SEASON - 1)]
    big = pairs[pairs.os_wins >= 9].sort_values(["os_wins", "season"], ascending=[False, True])
    both = pairs.dropna(subset=["os_win_pct", "os_win_pct_next"])
    r_os = float(np.corrcoef(both.os_win_pct, both.os_win_pct_next)[0, 1])
    r_win = float(np.corrcoef(pairs.win_pct, pairs.wins_next / pairs.games_next)[0, 1])
    allseasons = ts[ts.season.between(HIST_FIRST, SEASON)]
    rank = int((allseasons.os_wins > allseasons.query("team == @TEAM and season == @SEASON")
                .os_wins.iloc[0]).sum()) + 1
    summary = {
        "n_big": len(big),
        "big_os_pct": float(big.os_wins.sum() / big.os_games.sum()),
        "big_os_pct_next": float(big.os_wins_next.sum() / big.os_games_next.sum()),
        "big_wins": float((big.wins / big.games * 17).mean()),   # per 17 games
        "big_wins_next": float((big.wins_next / big.games_next * 17).mean()),
        "big_fewer_wins_next": int((big.wins_next / big.games_next < big.wins / big.games).sum()),
        "big_os_pct_next_below_60": int((big.os_win_pct_next < 0.6).sum()),
        "r_os": r_os, "n_pairs_os": len(both),
        "r_win": r_win, "n_pairs_win": len(pairs),
        "den_os_wins_rank": rank,
        "n_team_seasons": len(allseasons),
        "n_11plus": int((allseasons.os_wins >= 11).sum()),
        "list_11plus": allseasons[allseasons.os_wins >= 11]
        .sort_values("season")[["team", "season", "os_wins", "os_games"]].to_dict("records"),
    }
    return pairs, big, summary


# ---------------------------------------------------------------------------
# 3. The one-score games, play by play
# ---------------------------------------------------------------------------
BUCKETS = ["Turnovers", "Special teams & kicks", "Q4/OT offence", "Q4/OT defence", "Q1–Q3 plays"]


def bucket_epa(plays: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    """Split each play's EPA (from the team's point of view) into five non-overlapping buckets."""
    p = plays[plays.epa.notna() & plays.posteam.notna()].copy()
    p["team_epa"] = np.where(p.posteam == team, p.epa, -p.epa)
    st = (p.special_teams_play == 1) | p.play_type.isin(["field_goal", "extra_point", "punt", "kickoff"])
    to = (p.interception == 1) | (p.fumble_lost == 1)
    late = p.qtr >= 4
    p["bucket"] = np.select(
        [to, st, late & (p.posteam == team), late & (p.defteam == team)],
        BUCKETS[:4], BUCKETS[4])
    return p


def close_games(tg: pd.DataFrame, pbp: pd.DataFrame, season: int, game_type="REG"):
    games = tg[(tg.team == TEAM) & (tg.season == season) & tg.one_score]
    if game_type == "REG":
        games = games[games.game_type == "REG"]
    else:
        games = games[games.game_type != "REG"]
    rows, timelines, buckets, fourth = [], [], [], []
    for g in games.sort_values("gameday").itertuples():
        p = pbp[pbp.game_id == g.game_id].sort_values("play_id")
        pre_ok, post_ok = wp_reliable(p)
        wp = pd.Series(den_wp(p), index=p.index).where(pre_ok)
        wp_post = pd.Series(den_wp(p, post=True), index=p.index).where(post_ok)
        label = f"Wk {g.week} {'vs' if g.home else '@'} {g.opp}"
        b = bucket_epa(p)
        bsum = b.groupby("bucket").team_epa.sum().reindex(BUCKETS, fill_value=0.0)
        buckets.append(bsum.rename(label))
        den_off, opp_off = p.posteam == TEAM, p.posteam == g.opp
        giveaways = int(((p.interception == 1) | (p.fumble_lost == 1))[den_off].sum())
        takeaways = int(((p.interception == 1) | (p.fumble_lost == 1))[opp_off].sum())
        fum = p[(p.fumble == 1) & p.fumble_recovery_1_team.notna()]
        fga = p[p.field_goal_attempt == 1]
        xpa = p[p.extra_point_attempt == 1]
        go = p[(p.down == 4) & p.play_type.isin(["pass", "run"])]
        for r in go[(go.posteam == TEAM) & post_ok[go.index]].itertuples():
            fourth.append({"game": label, "qtr": r.qtr, "ydstogo": r.ydstogo,
                           "yardline_100": r.yardline_100,
                           "converted": int(r.fourth_down_converted == 1),
                           "den_wpa_pts": round(100 * r.wpa, 1)})
        # The single play that swung the game most towards Denver
        dwpa = np.where(post_ok, np.where(p.posteam == TEAM, p.wpa, -p.wpa), np.nan)
        top = p.iloc[int(np.nanargmax(dwpa))]
        # Denver's score margin before each 4th-quarter/OT snap: did they ever trail late?
        q4 = p[(p.qtr >= 4) & p.posteam.notna() & p.score_differential.notna()]
        q4_diff = np.where(q4.posteam == TEAM, q4.score_differential, -q4.score_differential)
        rows.append({
            "game_id": g.game_id, "game": label, "week": g.week, "opp": g.opp,
            "home": g.home, "den_pts": int(g.pf), "opp_pts": int(g.pa),
            "margin": int(g.margin), "result": {1.0: "W", 0.0: "L"}.get(g.win, "T"),
            "overtime": int(g.overtime == 1),
            "min_wp": float(np.nanmin(np.r_[wp.values, wp_post.values])),
            "max_wp": float(np.nanmax(np.r_[wp.values, wp_post.values])),
            "to_margin": takeaways - giveaways,
            "den_fumbles_recovered": int((fum.fumble_recovery_1_team == TEAM).sum()),
            "fumbles_total": len(fum),
            "den_fg": f"{int((fga[fga.posteam == TEAM].field_goal_result == 'made').sum())}/"
                      f"{int((fga.posteam == TEAM).sum())}",
            "opp_fg": f"{int((fga[fga.posteam == g.opp].field_goal_result == 'made').sum())}/"
                      f"{int((fga.posteam == g.opp).sum())}",
            "opp_xp_missed": int(((xpa.posteam == g.opp) & (xpa.extra_point_result != "good")).sum()),
            "den_4th_go": int((go.posteam == TEAM).sum()),
            "den_4th_conv": int(((go.posteam == TEAM) & (go.fourth_down_converted == 1)).sum()),
            "q4_off_epa": float(bsum["Q4/OT offence"]), "q4_def_epa": float(bsum["Q4/OT defence"]),
            "net_epa": float(bsum.sum()),
            "q4_max_deficit": int(max(0, -q4_diff.min())) if len(q4_diff) else 0,
            "top_play_wpa": float(np.nanmax(dwpa)),
            "top_play": f"Q{int(top.qtr)}: " + str(top.desc)[:140],
        })
        t = pd.DataFrame({"game": label, "t": elapsed_seconds(p), "wp": wp.values}).dropna()
        end = 3600 if not g.overtime else t.t.max()
        t = pd.concat([t, pd.DataFrame({"game": [label], "t": [end], "wp": [float(g.win)]})])
        timelines.append(t)
    games_df = pd.DataFrame(rows)
    return (games_df, pd.concat(timelines, ignore_index=True) if timelines else pd.DataFrame(),
            pd.DataFrame(buckets), pd.DataFrame(fourth))


# ---------------------------------------------------------------------------
# 4. Skill signals vs luck signals (and how much each repeats year to year)
# ---------------------------------------------------------------------------
def fg_expected(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each field-goal attempt with the league make rate at that distance (5-yard band, same season)."""
    k = pbp[(pbp.field_goal_attempt == 1) & pbp.kick_distance.notna()].copy()
    k["made"] = (k.field_goal_result == "made").astype(float)
    k["band"] = (k.kick_distance.clip(18, 64) // 5) * 5
    k["p_make"] = k.groupby(["season", "band"]).made.transform("mean")
    return k


def skill_signals(pbp: pd.DataFrame, ts: pd.DataFrame, epa: pd.DataFrame, fg: pd.DataFrame):
    reg = pbp[pbp.season_type == "REG"]
    s = scrimmage(reg)
    q4d = s[s.qtr >= 4].groupby(["defteam", "season"]).epa.mean().rename("q4_def_epa")
    q4d.index.names = ["team", "season"]
    lc = s[(s.qtr >= 4) & (s.score_differential.abs() <= ONE_SCORE) & (s.qb_dropback == 1)]
    qb = lc.groupby(["posteam", "season"]).epa.mean().rename("late_close_dropback_epa")
    qb.index.names = ["team", "season"]
    fgr = fg[fg.season_type == "REG"].assign(oe=lambda d: d.made - d.p_make)
    own = fgr.groupby(["posteam", "season"]).oe.mean().rename("fg_over_exp")
    opp = fgr.groupby(["defteam", "season"]).oe.mean().rename("opp_fg_over_exp")
    own.index.names = opp.index.names = ["team", "season"]
    fum = reg[(reg.fumble == 1) & reg.fumble_recovery_1_team.notna()]
    long = pd.concat([fum[["season", "posteam", "fumble_recovery_1_team"]].rename(columns={"posteam": "team"}),
                      fum[["season", "defteam", "fumble_recovery_1_team"]].rename(columns={"defteam": "team"})])
    long["rec"] = (long.team == long.fumble_recovery_1_team).astype(float)
    fr = long.groupby(["team", "season"]).rec.mean().rename("fumble_recovery_rate")
    gv = reg.assign(t=(reg.interception == 1) | (reg.fumble_lost == 1))
    give = gv[gv.t].groupby(["posteam", "season"]).size()
    take = gv[gv.t].groupby(["defteam", "season"]).size()
    give.index.names = take.index.names = ["team", "season"]
    m = (ts.set_index(["team", "season"])[["games", "os_win_pct"]]
         .join([epa.set_index(["team", "season"]).net_epa, q4d, qb, own, opp, fr]))
    m["to_margin_pg"] = (take.reindex(m.index, fill_value=0) - give.reindex(m.index, fill_value=0)) / m.games
    m = m.reset_index()
    m = m[m.season >= PBP_FIRST]

    meta = {  # label, higher is better for the team?, what it is
        "net_epa": ("Overall efficiency (net EPA per play)", True),
        "q4_def_epa": ("4th-quarter defence (EPA allowed per play)", False),
        "late_close_dropback_epa": ("QB late & close (EPA per dropback, Q4/OT, within 8)", True),
        "fg_over_exp": ("Own field goals vs expected (per attempt)", True),
        "fumble_recovery_rate": ("Share of all fumbles recovered", True),
        "opp_fg_over_exp": ("Opponents' field goals vs expected (per attempt)", False),
        "to_margin_pg": ("Turnover margin per game", True),
        "os_win_pct": ("One-score win %", True),
    }
    nxt = m.copy()
    nxt["season"] -= 1
    pairs = m.merge(nxt, on=["team", "season"], suffixes=("", "_n"))
    pairs = pairs[pairs.season.isin(FIT) & pairs.season.add(1).isin(FIT)]
    cur = m[m.season == SEASON]
    den = cur[cur.team == TEAM].iloc[0]
    rows = []
    for col, (label, higher) in meta.items():
        pp = pairs[[col, col + "_n"]].dropna()
        r = float(np.corrcoef(pp[col], pp[col + "_n"])[0, 1])
        better = (cur[col] > den[col]) if higher else (cur[col] < den[col])
        rows.append({
            "metric": col, "label": label, "den_2025": float(den[col]),
            "league_avg_2025": float(cur[col].mean()), "den_rank_2025": int(better.sum()) + 1,
            "teams": int(cur[col].notna().sum()), "year_to_year_r": r, "n_pairs": len(pp),
            "repeats": "Repeats" if r >= 0.3 else ("Weakly" if r >= 0.15 else "Barely / not"),
        })
    return m, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. High-leverage luck
# ---------------------------------------------------------------------------
# nflverse publishes win probability (WP) for what actually happened. For the outcome
# that did not happen we need the WP of a hypothetical game state, so we train a
# stand-in model to reproduce nflverse's WP from the game state, then score the
# hypothetical states with it.
WP_FEATURES = ["score_diff", "game_secs", "half_secs", "is_ot", "yardline_100", "down",
               "ydstogo", "to_own", "to_opp", "home", "rec_2h", "diff_per_min"]


def wp_features(score_diff, game_secs, half_secs, qtr, yardline_100, down, ydstogo,
                to_own, to_opp, home, home_opening_kickoff):
    f = pd.DataFrame({
        "score_diff": np.asarray(score_diff, float), "game_secs": np.asarray(game_secs, float),
        "half_secs": np.asarray(half_secs, float), "is_ot": (np.asarray(qtr) >= 5).astype(float),
        "yardline_100": np.clip(np.asarray(yardline_100, float), 1, 99),
        "down": np.asarray(down, float), "ydstogo": np.asarray(ydstogo, float),
        "to_own": np.asarray(to_own, float), "to_opp": np.asarray(to_opp, float),
        "home": np.asarray(home, float),
    })
    # The team that kicked off to start the game receives the second-half kickoff
    rec = (f.home == 1) == (np.asarray(home_opening_kickoff) == 1)
    f["rec_2h"] = np.where(np.asarray(qtr) <= 2, rec.astype(float), 0.0)
    f["diff_per_min"] = f.score_diff / (f.game_secs / 60 + 1)
    return f[WP_FEATURES]


def features_from_plays(p: pd.DataFrame) -> pd.DataFrame:
    return wp_features(p.score_differential, p.game_seconds_remaining, p.half_seconds_remaining,
                       p.qtr, p.yardline_100, p.down, p.ydstogo, p.posteam_timeouts_remaining,
                       p.defteam_timeouts_remaining, p.posteam_type == "home", p.home_opening_kickoff)


def train_wp_model(pbp: pd.DataFrame):
    ok = pbp.down.notna() & pbp.wp.notna() & pbp.posteam.notna() & pbp.yardline_100.notna() \
        & pbp.game_seconds_remaining.notna() & pbp.ydstogo.notna()
    train = pbp[ok & pbp.season.isin(WP_TRAIN)]
    test = pbp[ok & (pbp.season == SEASON)]
    cst = [1 if c in ("score_diff", "diff_per_min") else (-1 if c == "yardline_100" else 0)
           for c in WP_FEATURES]
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                          monotonic_cst=cst, random_state=0)
    model.fit(features_from_plays(train), train.wp)
    err = np.abs(model.predict(features_from_plays(test)) - test.wp)
    ot = ot_untied(test)
    return model, {"mae_pts": float(100 * err.mean()), "p90_err_pts": float(100 * np.quantile(err, 0.9)),
                   "n_train": len(train), "n_test": len(test),
                   "ot_untied_mae_pts": float(100 * err[ot].mean()), "n_ot_untied": int(ot.sum())}


def next_scrimmage(pbp: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """Attach the next play with a down (same game) to each row in `plays`."""
    nxt = pbp[pbp.down.notna() & pbp.posteam.notna()][
        ["game_id", "play_id", "posteam", "yardline_100"]].rename(
        columns={"play_id": "nxt_play_id", "posteam": "nxt_posteam", "yardline_100": "nxt_yl"})
    left = plays.sort_values("play_id")
    out = pd.merge_asof(left, nxt.sort_values("nxt_play_id"), left_on="play_id",
                        right_on="nxt_play_id", by="game_id", direction="forward",
                        allow_exact_matches=False)
    return out.set_index(left.index)


def chance_plays(pbp: pd.DataFrame, ftn: pd.DataFrame, fg: pd.DataFrame, wp_model) -> pd.DataFrame:
    """Every high-leverage chance play with: P(good for offense), WP if good, WP if bad (offense view)."""
    hist = pbp[pbp.season.isin(FIT)]
    seasons = range(FTN_FIRST, LIVE + 1)
    p = pbp[pbp.season.isin(seasons) & pbp.posteam.notna() & pbp.wp.notna()].copy()
    p["wp_post_off"] = np.where(p.posteam == p.home_team, p.home_wp_post, p.away_wp_post)
    p = p[p.wp_post_off.notna()]
    p["ot_untied"] = ot_untied(p)
    p["secs_after"] = (p.game_seconds_remaining - 5).clip(lower=0)
    p["half_after"] = (p.half_seconds_remaining - 5).clip(lower=0)

    def wp_for(rows, holder_is_off, score_diff_off, yl_holder, down=1, togo=10, secs=None):
        """WP for the offense if `holder` has the ball in this state."""
        hold = np.asarray(holder_is_off, bool)
        f = wp_features(
            np.where(hold, score_diff_off, -np.asarray(score_diff_off, float)),
            rows.secs_after if secs is None else secs, rows.half_after, rows.qtr, yl_holder,
            np.broadcast_to(down, len(rows)),
            np.minimum(np.broadcast_to(togo, len(rows)), np.asarray(yl_holder, float)),
            np.where(hold, rows.posteam_timeouts_remaining, rows.defteam_timeouts_remaining),
            np.where(hold, rows.defteam_timeouts_remaining, rows.posteam_timeouts_remaining),
            np.where(hold, rows.posteam_type == "home", rows.posteam_type != "home"),
            rows.home_opening_kickoff)
        w = wp_model.predict(f).clip(0, 1)
        return np.where(hold, w, 1 - w)

    # Average field position (from the receiving team's 100-yard line) after a kickoff
    ko = next_scrimmage(pbp, pbp[pbp.play_type == "kickoff"])
    ko_start = ko[ko.nxt_yl.notna()].groupby(ko.season).nxt_yl.median()

    out = []

    # (a) Fumbles: does the fumbling side keep the ball?
    fhist = hist[(hist.fumble == 1) & hist.fumble_recovery_1_team.notna() & hist.fumbled_1_team.notna()]
    fhist = fhist.assign(keep=fhist.fumble_recovery_1_team == fhist.fumbled_1_team,
                         st=fhist.special_teams_play == 1)
    p_keep = fhist.groupby("st").keep.mean()
    f = p[(p.fumble == 1) & p.fumble_recovery_1_team.notna() & p.fumbled_1_team.notna()
          & (p.fumble_out_of_bounds != 1)].copy()
    f = next_scrimmage(pbp, f)
    f["fumbler_is_off"] = f.fumbled_1_team == f.posteam
    f["kept"] = f.fumble_recovery_1_team == f.fumbled_1_team
    f["p_keep"] = np.where(f.special_teams_play == 1, p_keep[True], p_keep[False])
    f["recovered_by_off"] = f.fumble_recovery_1_team == f.posteam
    # Ball spot (offense's yards to goal): next scrimmage play if no score, else the end of the run
    spot_next = np.where(f.nxt_posteam == f.posteam, f.nxt_yl, 100 - f.nxt_yl)
    spot_fallback = f.yardline_100 - f.yards_gained.fillna(0)
    f["spot_off"] = np.where((f.sp != 1) & f.nxt_yl.notna(), spot_next, spot_fallback).clip(1, 99)
    # Hypothetical: the *other* side recovers at the same spot, score as before the play
    hyp_holder_off = ~f.recovered_by_off
    f["wp_hyp"] = wp_for(f, hyp_holder_off, f.score_differential,
                         np.where(hyp_holder_off, f.spot_off, 100 - f.spot_off))
    p_good_off = np.where(f.fumbler_is_off, f.p_keep, 1 - f.p_keep)  # good for offense = offense recovers
    out.append(pd.DataFrame({
        "type": "Fumble recovery", "good_off": f.recovered_by_off, "p_good_off": p_good_off,
        "wp_actual": f.wp_post_off, "wp_hyp": f.wp_hyp, "who": "both"}, index=f.index))

    # (b) Opponents' field goals and extra points vs league make rate
    k = fg[fg.season.isin(seasons)][["p_make"]]
    kk = p[p.field_goal_attempt == 1].join(k, how="inner")
    made = kk.field_goal_result == "made"
    pre = kk.score_differential
    recv_yl = kk.season.map(ko_start).fillna(70)
    # Made -> hypothetical miss: other team's ball at the spot of the kick (or its own 20)
    miss_yl = 100 - np.maximum(kk.yardline_100 + 7, 20)
    wp_miss = wp_for(kk, np.zeros(len(kk), bool), pre, miss_yl)
    wp_make = wp_for(kk, np.zeros(len(kk), bool), pre + 3, recv_yl)
    out.append(pd.DataFrame({
        "type": "Opponent kick", "good_off": made, "p_good_off": kk.p_make,
        "wp_actual": kk.wp_post_off, "wp_hyp": np.where(made, wp_miss, wp_make), "who": "def"},
        index=kk.index))
    xp = p[(p.extra_point_attempt == 1) & p.extra_point_result.notna()].copy()
    xp["made"] = xp.extra_point_result == "good"
    xp_rate = pbp[(pbp.extra_point_attempt == 1) & pbp.extra_point_result.notna()] \
        .assign(m=lambda d: d.extra_point_result == "good").groupby("season").m.mean()
    recv_xp = xp.season.map(ko_start).fillna(70)
    # score_differential on the try is the offense lead after the touchdown, before the kick
    wp_x_make = wp_for(xp, np.zeros(len(xp), bool), xp.score_differential + 1, recv_xp)
    wp_x_miss = wp_for(xp, np.zeros(len(xp), bool), xp.score_differential, recv_xp)
    out.append(pd.DataFrame({
        "type": "Opponent kick", "good_off": xp.made, "p_good_off": xp.season.map(xp_rate),
        "wp_actual": xp.wp_post_off, "wp_hyp": np.where(xp.made, wp_x_miss, wp_x_make), "who": "def"},
        index=xp.index))

    # (c) Interceptions vs interception-worthy throws (FTN charting)
    ftn = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    ftn["play_id"] = ftn.play_id.astype(float)
    # Plays with an accepted penalty are left out: the flag, not chance, settled them
    throws = p[(p.pass_attempt == 1) & (p.sack != 1) & (p.play_type == "pass") & (p.penalty != 1)]
    throws = throws.reset_index().merge(ftn[["game_id", "play_id", "is_interception_worthy"]],
                                        on=["game_id", "play_id"], how="inner").set_index("index")
    throws["worthy"] = throws.is_interception_worthy.astype(bool)
    th = throws[throws.season < SEASON]
    p_int = th.groupby("worthy").interception.mean()
    throws["p_int"] = throws.worthy.map(p_int)
    picked = throws.interception == 1
    # Not picked -> hypothetical pick at the target spot; picked -> hypothetical incompletion
    spot = (throws.yardline_100 - throws.air_yards.fillna(10)).clip(upper=99)
    int_yl = np.where(spot <= 0, 80, 100 - spot)
    wp_int = wp_for(throws, np.zeros(len(throws), bool), throws.score_differential, int_yl)
    on_downs = throws.down == 4
    wp_inc = np.where(
        on_downs,
        wp_for(throws, np.zeros(len(throws), bool), throws.score_differential, 100 - throws.yardline_100),
        wp_for(throws, np.ones(len(throws), bool), throws.score_differential, throws.yardline_100,
               down=(throws.down + 1).clip(upper=4), togo=throws.ydstogo))
    out.append(pd.DataFrame({
        "type": "Interception luck", "good_off": ~picked, "p_good_off": 1 - throws.p_int,
        "wp_actual": throws.wp_post_off, "wp_hyp": np.where(picked, wp_inc, wp_int),
        "worthy": throws.worthy, "who": "both"}, index=throws.index))

    # (d) 4th-down attempts vs league conversion rate at that distance
    def togo_band(y):
        return pd.cut(y, [0, 1, 2, 3, 5, 10, 99], labels=["1", "2", "3", "4-5", "6-10", "11+"])

    def is_go(d):
        return (d.down == 4) & d.play_type.isin(["pass", "run"]) & (d.qb_kneel != 1) \
            & (d.qb_spike != 1) & (d.fumble != 1) & (d.interception != 1) & (d.penalty != 1) \
            & ((d.fourth_down_converted == 1) | (d.fourth_down_failed == 1))

    gh = hist[is_go(hist)]
    conv_rate = gh.assign(b=togo_band(gh.ydstogo)).groupby("b", observed=True).fourth_down_converted.mean()
    go = p[is_go(p)].copy()
    go["p_conv"] = togo_band(go.ydstogo).map(conv_rate).astype(float)
    conv = go.fourth_down_converted == 1
    goal = go.ydstogo >= go.yardline_100
    recv_go = go.season.map(ko_start).fillna(70)
    wp_fail = wp_for(go, np.zeros(len(go), bool), go.score_differential, 100 - go.yardline_100)
    wp_conv = np.where(
        goal, wp_for(go, np.zeros(len(go), bool), go.score_differential + 7, recv_go),
        wp_for(go, np.ones(len(go), bool), go.score_differential, go.yardline_100 - go.ydstogo))
    out.append(pd.DataFrame({
        "type": "4th-down conversion", "good_off": conv, "p_good_off": go.p_conv,
        "wp_actual": go.wp_post_off, "wp_hyp": np.where(conv, wp_fail, wp_conv), "who": "both"},
        index=go.index))

    c = pd.concat(out)
    c = c[c.p_good_off.notna() & c.wp_hyp.notna()]
    c = c.join(p[["game_id", "season", "season_type", "week", "posteam", "defteam", "qtr", "desc", "ot_untied"]])
    c["good_off"] = c.good_off.astype(bool)
    # Luck (offense view) = actual WP - probability-weighted average of the two outcomes
    p_actual = np.where(c.good_off, c.p_good_off, 1 - c.p_good_off)
    c["swing_off"] = np.where(c.good_off, c.wp_actual - c.wp_hyp, c.wp_hyp - c.wp_actual)
    c["luck_off"] = (1 - p_actual) * (c.wp_actual - c.wp_hyp)
    rates = {"p_keep_fumble_scrimmage": float(p_keep[False]), "p_keep_fumble_st": float(p_keep[True]),
             "p_int_worthy": float(p_int[True]), "p_int_not_worthy": float(p_int[False]),
             "n_worthy_hist": int((th.worthy).sum()),
             "fourth_conv_rate": {str(k_): float(v) for k_, v in conv_rate.items()},
             "ko_start_2025": float(ko_start.get(SEASON, np.nan))}
    return c, rates


def team_luck(c: pd.DataFrame, team: str) -> pd.DataFrame:
    """Chance plays from one team's point of view: luck, P(good), swing, actual outcome."""
    keep = ["type", "game_id", "season", "season_type", "week", "qtr", "desc", "ot_untied"]
    off = c[(c.posteam == team) & (c.who == "both")]
    dfn = c[(c.defteam == team)]
    a = off[keep].assign(luck=off.luck_off, q=off.p_good_off, swing=off.swing_off, good=off.good_off)
    b = dfn[keep].assign(luck=-dfn.luck_off, q=1 - dfn.p_good_off, swing=dfn.swing_off,
                         good=~dfn.good_off)
    return pd.concat([a, b]).assign(team=team)


def luck_tables(c: pd.DataFrame, games: pd.DataFrame, tg: pd.DataFrame):
    teams = sorted(set(c.posteam.dropna()))
    allt = pd.concat([team_luck(c, t) for t in teams])
    reg = allt[allt.season_type == "REG"]
    by_season = reg.groupby(["team", "season"]).luck.sum().rename("luck").reset_index()
    nxt = by_season.assign(season=by_season.season - 1)
    pr = by_season.merge(nxt, on=["team", "season"], suffixes=("", "_next"))
    pr = pr[pr.season + 1 < LIVE]
    r = float(np.corrcoef(pr.luck, pr.luck_next)[0, 1])
    den = allt[allt.team == TEAM]
    per_game = (den[den.game_id.isin(games.game_id)].groupby(["game_id", "type"]).luck.sum()
                .unstack(fill_value=0.0))
    g = games.set_index("game_id").join(per_game).fillna(0.0)
    types = [t for t in ["Fumble recovery", "Opponent kick", "Interception luck", "4th-down conversion"]
             if t in g.columns]
    g["luck_total"] = g[types].sum(axis=1)
    result = (g.result == "W").astype(float)
    g["luck_adj_win_chance"] = (result - g.luck_total).clip(0, 1)
    g["decided_by_luck"] = (g.result == "W") & (g.luck_adj_win_chance < 0.5)

    # Simulation: re-draw every chance play in the close games at its normal rate
    plays = den[den.game_id.isin(games.game_id)]
    sims = np.zeros((N_SIMS, len(g)))
    rng = np.random.default_rng(SEED)   # own generator, so one season's results never depend on another's
    for j, gid in enumerate(g.index):
        pl = plays[plays.game_id == gid]
        draws = rng.random((N_SIMS, len(pl))) < pl.q.values
        shift = ((draws.astype(float) - pl.good.values.astype(float)) * pl.swing.values).sum(axis=1)
        chance = np.clip(result.iloc[j] + shift, 0, 1)
        sims[:, j] = rng.random(N_SIMS) < chance
    wins = sims.sum(axis=1)
    sim = {"expected_wins": float(wins.mean()), "n_games": len(g),
           "p10": float(np.percentile(wins, 10)), "p90": float(np.percentile(wins, 90)),
           "p_11_or_more": float((wins >= 11).mean()),
           "dist": {int(k): float(v) for k, v in pd.Series(wins).value_counts(normalize=True).sort_index().items()}}
    cur = by_season[by_season.season == SEASON].sort_values("luck", ascending=False).reset_index(drop=True)
    den_season = den[den.season_type == "REG"]
    # Sensitivity: the same totals without overtime plays after a score, where the stand-in model is least reliable
    cur_x = (reg[(reg.season == SEASON) & ~reg.ot_untied].groupby("team").luck.sum()
             .sort_values(ascending=False).reset_index())
    summary = {
        "den_luck_2025": float(cur.loc[cur.team == TEAM, "luck"].iloc[0]),
        "den_luck_rank_2025": int(cur.index[cur.team == TEAM][0]) + 1,
        "league_luck_sd_2025": float(cur.luck.std()),
        "den_luck_by_type_2025": den_season[den_season.season == SEASON].groupby("type").luck.sum().to_dict(),
        "den_luck_2025_excl_ot": float(cur_x.loc[cur_x.team == TEAM, "luck"].iloc[0]),
        "den_luck_rank_2025_excl_ot": int(cur_x.index[cur_x.team == TEAM][0]) + 1,
        "n_ot_untied_den_2025": int(den_season[den_season.season == SEASON].ot_untied.sum()),
        "den_luck_close_games": float(g.luck_total.sum()),
        "n_decided_by_luck": int(g.decided_by_luck.sum()),
        "luck_year_to_year_r": r, "luck_pairs": len(pr),
        "n_chance_plays_den_2025": int(((den.season == SEASON) & (den.season_type == "REG")).sum()),
        "simulation": sim,
    }
    top = plays.sort_values("luck", key=np.abs, ascending=False).head(12)
    return g.reset_index(), by_season, summary, top, allt


# ---------------------------------------------------------------------------
# 6. Denver across seasons (same coach and QB since 2024)
# ---------------------------------------------------------------------------
def poisson_binomial_tail(k: int, ps) -> float:
    """P(at least k successes) when each trial has its own success probability."""
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[k:].sum())


def denver_seasons(m: pd.DataFrame) -> pd.DataFrame:
    rank = m.groupby("season").net_epa.rank(ascending=False)
    d = m[(m.team == TEAM) & (m.season >= 2023)].copy()
    d["net_epa_rank"] = rank.loc[d.index].astype(int)
    d["exp_os_wins"] = d.exp_os_pct * d.os_games
    d["record"] = [record(w, g) for w, g in zip(d.wins, d.games)]
    d["os_record"] = [record(w, g) for w, g in zip(d.os_wins, d.os_games)]
    return d[["season", "games", "wins", "record", "pf", "pa", "pyth_wins", "epa_wins", "net_epa",
              "net_epa_rank", "os_games", "os_wins", "os_record", "exp_os_pct", "exp_os_wins"]]


def comeback_baseline(tg: pd.DataFrame, pbp: pd.DataFrame, seasons=FIT) -> dict:
    """League-wide: in what share of one-score wins did the winner trail at some point in the 4th quarter/OT?"""
    p = pbp[(pbp.qtr >= 4) & pbp.posteam.notna() & pbp.score_differential.notna() & pbp.season.isin(seasons)
            & (pbp.season_type == "REG")]
    hd = np.where(p.posteam == p.home_team, p.score_differential, -p.score_differential)   # home team's margin
    g = pd.DataFrame({"game_id": p.game_id.values, "hd": hd}).groupby("game_id").hd.agg(["min", "max"])
    w = tg[(tg.win == 1) & tg.one_score & (tg.game_type == "REG") & tg.season.isin(seasons)
           & tg.game_id.isin(g.index)]
    trailed = np.where(w.home == 1, w.game_id.map(g["min"]) < 0, w.game_id.map(g["max"]) > 0)
    return {"share_trailed_q4": float(trailed.mean()), "n_wins": len(w),
            "seasons": f"{min(seasons)}–{max(seasons)}"}


def season_extras(pbp: pd.DataFrame, luck_by_season: pd.DataFrame, seasons) -> pd.DataFrame:
    """Denver's 4th-quarter/OT net EPA per play and chance-play luck each season, with league ranks."""
    s = scrimmage(pbp[(pbp.qtr >= 4) & pbp.season.isin(seasons) & (pbp.season_type == "REG")])
    off = s.groupby(["season", "posteam"]).epa.mean().rename_axis(["season", "team"])
    dfn = s.groupby(["season", "defteam"]).epa.mean().rename_axis(["season", "team"])
    q4 = (off - dfn).rename("q4_net").reset_index()
    q4["q4_rank"] = q4.groupby("season").q4_net.rank(ascending=False).astype(int)
    lk = luck_by_season[luck_by_season.season.isin(seasons)].copy()
    lk["luck_rank"] = lk.groupby("season").luck.rank(ascending=False).astype(int)
    return (q4[q4.team == TEAM].merge(lk[lk.team == TEAM], on=["season", "team"], how="left")
            .drop(columns="team").reset_index(drop=True))


def trajectory_games(tg: pd.DataFrame, pbp: pd.DataFrame, epa: pd.DataFrame, years) -> pd.DataFrame:
    """Every regular-season game 2024 on, with Denver's net EPA per play and a rolling 5-game average."""
    logs = []
    for yr in years:
        lg = game_log(tg, pbp, epa, yr).sort_values("week")
        lg["season"] = yr
        lg["rolling5"] = lg.den_net_epa.rolling(5, min_periods=3).mean()   # resets each season
        logs.append(lg)
    return pd.concat(logs, ignore_index=True)


# ---------------------------------------------------------------------------
# 6b. A second opinion: the deserve-to-win meter
# ---------------------------------------------------------------------------
# Method and weights come from the public nfl_simulator project (github.com/dgrifka/nfl_simulator,
# v2.1.3, MIT licence); the code below is a rebuild from its published formula, not that project's
# code. Each team's success rate and yards per play (takeaways folded in) are turned into likely
# points by weights fitted on 2016-2023, and the meter is the share of draws in which the home
# side's play comes out ahead. It reads play-by-play only, so it is independent of win probability
# and of everything else on this page.
METER = {
    "name": "nfl_simulator", "version": "2.1.3", "url": "https://github.com/dgrifka/nfl_simulator",
    "mean": [-16.82928858521862, 35.126158542744385, 4.17779695298846],   # intercept, success rate, yards/play
    "cov": [[0.44744359140931866, -0.8344795964530172, -0.011417952905383031],
            [-0.8344795964530172, 3.5714984127365432, -0.13067200144483776],
            [-0.011417952905383031, -0.13067200144483776, 0.012086565677481221]],
    "sigma": 5.4528, "draws": 40_000,
    "example": {"game_id": "2025_01_CIN_CLE", "home": "Cleveland", "published": 0.749},   # from its README
}
METER_COLS = ["game_id", "season_type", "posteam", "defteam", "home_team", "away_team", "play_type", "epa",
              "success", "yards_gained", "interception", "fumble_lost", "two_point_attempt", "return_yards",
              "fumble_recovery_1_team", "fumble_recovery_1_yards", "fumble_recovery_2_team",
              "fumble_recovery_2_yards"]


def load_meter_plays(season: int, refresh: bool) -> pd.DataFrame:
    """The plays the meter reads: regular-season passes and runs with EPA, no two-point tries."""
    df = cached(f"meter_{season}", lambda: nfl.load_pbp(season).to_pandas()[METER_COLS], refresh,
                12 if season == LIVE else None)
    df = df[df.play_type.isin(["pass", "run"]) & df.epa.notna() & df.posteam.notna() & df.defteam.notna()
            & (df.two_point_attempt == 0) & (df.season_type == "REG")].copy()
    for col in ["posteam", "defteam", "home_team", "away_team", "fumble_recovery_1_team", "fumble_recovery_2_team"]:
        df[col] = df[col].replace(FRANCHISE)
    return df


def meter_side(g: pd.DataFrame, team: str) -> dict:
    """One team's inputs in one game. A takeaway counts as one more play in the success rate for the
    team that took the ball (a success when the offence lost expected points on it); its return
    yards are added to yards per play, which is still divided by the team's own plays only."""
    own = g[g.posteam == team]
    took = g[(g.defteam == team) & ((g.interception.fillna(0) == 1) | (g.fumble_lost.fillna(0) == 1))]
    fum = np.where(took.fumble_recovery_1_team == team, took.fumble_recovery_1_yards.fillna(0),
                   np.where(took.fumble_recovery_2_team == team, took.fumble_recovery_2_yards.fillna(0), 0.0))
    returns = float(np.where(took.interception.fillna(0) == 1, took.return_yards.fillna(0), fum).sum())
    n, k = len(own), int(own.success.fillna(0).sum())
    t, ts = len(took), int((took.epa < 0).sum())
    return {"plays": n, "k": k + ts, "n": n + t, "rate": (k + ts) / (n + t),
            "ypp": (float(own.yards_gained.sum()) + returns) / n, "y_sd": float(own.yards_gained.std())}


def deserve_to_win(plays: pd.DataFrame, game_id: str) -> dict:
    """Home team's deserve-to-win share and both teams' likely points for one finished game."""
    g = plays[plays.game_id == game_id]
    home, away = g.home_team.iloc[0], g.away_team.iloc[0]
    mean = np.array(METER["mean"])
    rng = np.random.default_rng(zlib.crc32(game_id.encode()))   # each game has its own generator
    w = rng.multivariate_normal(mean, np.array(METER["cov"]), METER["draws"])
    side, draw = {}, {}
    for team in (home, away):
        sd = side[team] = meter_side(g, team)
        rate = rng.beta(sd["k"] + 1, sd["n"] - sd["k"] + 1, METER["draws"])
        ypp = rng.normal(sd["ypp"], sd["y_sd"] / np.sqrt(sd["plays"]), METER["draws"])
        draw[team] = w[:, 1] * rate + w[:, 2] * ypp
        sd["likely_pts"] = float(mean[0] + mean[1] * sd["rate"] + mean[2] * sd["ypp"])
    return {"home": home, "away": away, "p_home": float(ndtr((draw[home] - draw[away]) / METER["sigma"]).mean()),
            "home_likely": side[home]["likely_pts"], "away_likely": side[away]["likely_pts"]}


def denver_meter(plays: pd.DataFrame, tg: pd.DataFrame, season: int) -> pd.DataFrame:
    """Deserve-to-win share and deserved margin for each of Denver's regular-season games."""
    g = tg[(tg.team == TEAM) & (tg.season == season) & (tg.game_type == "REG")].sort_values("week")
    rows = []
    for r in g.itertuples():
        m = deserve_to_win(plays, r.game_id)
        at_home = m["home"] == TEAM
        rows.append({"game_id": r.game_id, "season": season, "week": r.week,
                     "game": f"Wk {r.week} {'vs' if r.home else '@'} {r.opp}",
                     "result": "W" if r.win == 1 else ("L" if r.win == 0 else "T"),
                     "den_pts": int(r.pf), "opp_pts": int(r.pa), "one_score": bool(r.one_score),
                     "deserve_to_win": m["p_home"] if at_home else 1 - m["p_home"],
                     "deserved_margin": (m["home_likely"] - m["away_likely"]) * (1 if at_home else -1)})
    return pd.DataFrame(rows)


def meter_summary(d: pd.DataFrame) -> dict:
    c = d[d.one_score]
    return {"games": len(d), "wins": int((d.result == "W").sum()), "deserved_wins": float(d.deserve_to_win.sum()),
            "close_games": len(c), "close_wins": int((c.result == "W").sum()),
            "close_deserved_wins": float(c.deserve_to_win.sum()),
            "close_better_side": int((c.deserve_to_win > 0.5).sum())}


# ---------------------------------------------------------------------------
# 7. Season retrospective: game log, offence vs defence, win ranges, close-game models,
#    matched teams and robustness checks
# ---------------------------------------------------------------------------
def game_log(tg: pd.DataFrame, pbp: pd.DataFrame, epa: pd.DataFrame, season: int) -> pd.DataFrame:
    """All of Denver's regular-season games with the opponent's season-long efficiency."""
    g = tg[(tg.team == TEAM) & (tg.season == season) & (tg.game_type == "REG")].sort_values("week")
    s = scrimmage(pbp[pbp.game_id.isin(g.game_id)])
    net = s[s.posteam == TEAM].groupby("game_id").epa.mean() - s[s.defteam == TEAM].groupby("game_id").epa.mean()
    e = epa[epa.season == season].assign(rank=lambda d: d.net_epa.rank(ascending=False).astype(int))
    e = e.set_index("team")
    out = g.assign(
        game=[f"Wk {w} {'vs' if h else '@'} {o}" for w, h, o in zip(g.week, g.home, g.opp)],
        result=np.where(g.win == 1, "W", np.where(g.win == 0, "L", "T")),
        den_net_epa=g.game_id.map(net), opp_net_epa=g.opp.map(e.net_epa), opp_rank=g.opp.map(e["rank"]),
    )
    return out[["game_id", "week", "game", "opp", "home", "site", "result", "pf", "pa", "margin", "one_score",
                "den_net_epa", "opp_net_epa", "opp_rank"]].reset_index(drop=True)


PROFILE = [  # (side, metric, label, higher is better for Denver?)
    ("Offence", "epa", "EPA per play", True), ("Offence", "success", "Success rate", True),
    ("Offence", "pass_epa", "Pass EPA per dropback", True), ("Offence", "rush_epa", "Rush EPA per carry", True),
    ("Offence", "sack_rate", "Sack rate (sacks per dropback)", False),
    ("Offence", "explosive", "Explosive play rate", True), ("Offence", "third", "3rd-down conversion", True),
    ("Offence", "red_zone", "Red-zone TD rate (drives)", True),
    ("Defence", "epa", "EPA allowed per play", False), ("Defence", "success", "Success rate allowed", False),
    ("Defence", "pass_epa", "Pass EPA allowed per dropback", False),
    ("Defence", "rush_epa", "Rush EPA allowed per carry", False),
    ("Defence", "sack_rate", "Sack rate (sacks per dropback)", True),
    ("Defence", "qb_hit", "QB-hit rate (per dropback)", True),
    ("Defence", "explosive", "Explosive plays allowed", False), ("Defence", "third", "3rd-down conversions allowed", False),
    ("Defence", "red_zone", "Red-zone TD rate allowed", False),
]


def off_def_profile(pbp: pd.DataFrame, seasons=(2024, 2025)) -> pd.DataFrame:
    """Offence and defence, split by play type and situation, for every team; Denver's values and ranks."""
    reg = pbp[(pbp.season.isin(seasons)) & (pbp.season_type == "REG")]
    s = scrimmage(reg).assign(
        expl=lambda d: (((d["pass"] == 1) & (d.yards_gained >= 20)) | ((d.rush == 1) & (d.yards_gained >= 10))))
    third = reg[(reg.down == 3) & ((reg.third_down_converted == 1) | (reg.third_down_failed == 1))]
    rz = s[s.yardline_100 <= 20].groupby(["game_id", "fixed_drive"]).agg(
        posteam=("posteam", "first"), defteam=("defteam", "first"), season=("season", "first"),
        td=("fixed_drive_result", lambda r: (r == "Touchdown").any()))
    drop = s[s.qb_dropback == 1]
    rows = {}
    for side, key in (("Offence", "posteam"), ("Defence", "defteam")):
        k = [key, "season"]
        rows[side] = pd.DataFrame({
            "epa": s.groupby(k).epa.mean(), "success": s.groupby(k).success.mean(),
            "pass_epa": s[s["pass"] == 1].groupby(k).epa.mean(), "rush_epa": s[s.rush == 1].groupby(k).epa.mean(),
            "sack_rate": drop.groupby(k).sack.mean(), "qb_hit": drop.groupby(k).qb_hit.mean(),
            "explosive": s.groupby(k).expl.mean(), "third": third.groupby(k).third_down_converted.mean(),
            "red_zone": rz.groupby(k).td.mean(),
        })
        rows[side].index.names = ["team", "season"]
    out = []
    for side, metric, label, higher in PROFILE:
        col = rows[side][metric].unstack("season")
        rec = {"side": side, "metric": metric, "label": label}
        for yr in seasons:
            v = col[yr]
            rank = v.rank(ascending=not higher, method="min")
            rec[f"den_{yr}"], rec[f"rank_{yr}"], rec[f"league_{yr}"] = float(v[TEAM]), int(rank[TEAM]), float(v.mean())
        out.append(rec)
    return pd.DataFrame(out)


def fit_margin_model(tg: pd.DataFrame, epa: pd.DataFrame):
    """Game margin from season-long efficiency gap and home field: margin = h*site + b*(net - opp_net).

    site is +1 for the home team and 0 at a neutral site, so the same h applies with the sign flipped for the
    away team (no separate intercept)."""
    g = tg[(tg.game_type == "REG") & tg.season.isin(FIT)].merge(
        epa[["team", "season", "net_epa"]], on=["team", "season"]).merge(
        epa[["team", "season", "net_epa"]].rename(columns={"team": "opp", "net_epa": "opp_net"}),
        on=["opp", "season"])
    g = g[g.home == 1]   # one row per game
    X = np.column_stack([g.site, g.net_epa - g.opp_net])
    beta, *_ = np.linalg.lstsq(X, g.margin.values, rcond=None)
    sd = float(np.std(g.margin.values - X @ beta, ddof=2))
    return {"home": float(beta[0]), "slope": float(beta[1]), "sd": sd, "n": len(g),
            "n_neutral": int((g.site == 0).sum())}


def win_ranges(den: pd.Series, log: pd.DataFrame, mm: dict, models: dict, m: pd.DataFrame) -> dict:
    """Plausible win totals instead of single numbers."""
    n = int(den.games)
    # 1) Pythagorean: a team that wins p of its games still ends anywhere in a binomial range
    p = float(den.pyth_pct)
    pyth = np.random.default_rng(7).binomial(n, p, N_SIMS)
    # 2) Efficiency regression: its prediction error across team-seasons
    fit = m[m.season.isin(FIT)]
    a, b = models["epa_win_model"]["intercept"], models["epa_win_model"]["slope"]
    resid_sd = float(np.std(fit.win_pct - (a + b * fit.net_epa), ddof=2) * n)
    # 3) Game-by-game: Denver's and each opponent's season efficiency, home field and normal game-to-game noise
    mu = mm["home"] * log.site.values + mm["slope"] * (den.net_epa - log.opp_net_epa.values)
    margins = np.random.default_rng(SEED).normal(mu, mm["sd"], (N_SIMS, len(mu)))
    sim = (margins > 0).sum(axis=1)
    q = lambda x: (float(np.percentile(x, 10)), float(np.percentile(x, 90)))   # noqa: E731
    return {
        "actual": float(den.wins),
        "pyth_mean": float(den.pyth_wins), "pyth_80": q(pyth), "pyth_p_actual": float((pyth >= den.wins).mean()),
        "epa_mean": float(den.epa_wins), "epa_80": (float(den.epa_wins - 1.2816 * resid_sd),
                                                     float(den.epa_wins + 1.2816 * resid_sd)),
        "epa_resid_sd": resid_sd,
        "epa_p_actual": float(1 - _norm_cdf((den.wins - 0.5 - den.epa_wins) / resid_sd)[0]),
        "sim_mean": float(sim.mean()), "sim_80": q(sim), "sim_p_actual": float((sim >= den.wins).mean()),
        "sim_dist": {int(k): float(v) for k, v in pd.Series(sim).value_counts(normalize=True).sort_index().items()},
        "game_p": [float(x) for x in 1 - _norm_cdf(-mu / mm["sd"])],
    }


def _norm_cdf(x):
    from math import erf, sqrt
    return np.array([0.5 * (1 + erf(v / sqrt(2))) for v in np.atleast_1d(x)])


def close_game_models(tg: pd.DataFrame, epa: pd.DataFrame, sm: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Four views of Denver's expected close-game record, fitted on 2011-2024 one-score games.

    A: season-long efficiency of both teams + home field (the full-game profile)
    B: pregame strength only (both teams' previous-season efficiency + home field)
    C: B plus previous-season late-game performance (QB late & close, 4th-quarter defence)
    A look-back test (each season scored by a model fitted on all the other seasons) shows whether late-game
    ability adds anything. It is not a forecast test: the other seasons include later ones, and model A's
    efficiency figures include the game being predicted.

    Every input is "this team minus the opponent" and site is +1 home, -1 away, 0 neutral, with no separate
    intercept. Swapping the two teams therefore flips the sign of every input, so their win chances must sum to
    one; the function stops if they don't."""
    from sklearn.linear_model import LogisticRegression
    feat = sm[["team", "season", "net_epa", "late_close_dropback_epa", "q4_def_epa"]].copy()
    prev = feat.assign(season=feat.season + 1).rename(columns={
        "net_epa": "prev_net", "late_close_dropback_epa": "prev_qb", "q4_def_epa": "prev_q4d"})
    feat = feat[["team", "season", "net_epa"]].merge(prev, on=["team", "season"], how="left")

    def build(d):
        d = d.merge(feat, on=["team", "season"]).merge(
            feat.rename(columns=lambda c: c if c == "season" else "opp_" + c).rename(columns={"opp_team": "opp"}),
            on=["opp", "season"])
        d["d_net"], d["d_prev"] = d.net_epa - d.opp_net_epa, d.prev_net - d.opp_prev_net
        d["d_qb"], d["d_q4d"] = d.prev_qb - d.opp_prev_qb, -(d.prev_q4d - d.opp_prev_q4d)
        return d

    hist = tg[(tg.game_type == "REG") & tg.one_score & (tg.margin != 0) & tg.season.between(PBP_FIRST + 1, FIT.stop - 1)]
    both = build(hist).dropna(subset=["d_prev", "d_qb", "d_q4d"])   # each game from both teams' side
    hist = both[both.home == 1]                                      # one row per game for fitting
    specs = {"A": ["site", "d_net"], "B": ["site", "d_prev"], "C": ["site", "d_prev", "d_qb", "d_q4d"]}
    y = (hist.margin > 0).astype(int).values
    res = {"n_games": len(hist), "n_neutral": int((hist.site == 0).sum())}
    den = build(tg[tg.game_id.isin(games.game_id) & (tg.team == TEAM)])
    opp = build(tg[tg.game_id.isin(games.game_id) & (tg.team != TEAM)]).set_index("game_id").loc[den.game_id]

    def fit(X, t):   # no intercept: home field is carried by site alone
        return LogisticRegression(C=1e6, max_iter=1000, fit_intercept=False).fit(X, t)
    for name, cols in specs.items():
        losses = []
        for s in sorted(hist.season.unique()):   # leave one season out
            tr, te = hist.season != s, hist.season == s
            mdl = fit(hist.loc[tr, cols], y[tr])
            pr = np.clip(mdl.predict_proba(hist.loc[te, cols])[:, 1], 1e-6, 1 - 1e-6)
            losses.append(-(y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr)))
        mdl = fit(hist[cols], y)
        p = mdl.predict_proba(den[cols])[:, 1]
        # Test: in every game the two teams' win chances sum to one
        pair = pd.Series(mdl.predict_proba(both[cols])[:, 1], index=both.game_id.values).groupby(level=0).sum()
        gap = max(float((pair - 1).abs().max()), float(np.abs(p + mdl.predict_proba(opp[cols])[:, 1] - 1).max()))
        assert gap < 1e-9, f"model {name}: home and away win chances don't sum to one (off by {gap:.4f})"
        res[name] = {"log_loss": float(np.concatenate(losses).mean()), "coefs": dict(zip(cols, map(float, mdl.coef_[0]))),
                     "max_symmetry_gap": gap,
                     "den_exp_wins": float(p.sum()), "den_rate": float(p.mean()),
                     "p_at_least_actual": poisson_binomial_tail(int((den.win == 1).sum()), p)}
    res["coin_log_loss"] = float(np.log(2))
    res["den_games"] = len(den)
    return res


def model_a_leave_out(tg: pd.DataFrame, pbp: pd.DataFrame, games: pd.DataFrame, cgm: dict) -> dict:
    """Model A again, with each game removed from both teams' season efficiency before it is predicted.

    Model A's inputs are full-season figures, so each game helps to predict itself. Two checks: (1) remove each of
    Denver's close games from both teams' averages and keep the fitted model; (2) do the same for every game the
    model is fitted on, and refit. Both still use later games in the same season, so this stays a look-back."""
    from sklearn.linear_model import LogisticRegression
    sc = scrimmage(pbp[pbp.season_type == "REG"])
    per = []
    for col, lab in (("posteam", "off"), ("defteam", "def")):
        x = sc.groupby(["game_id", col]).epa.agg(["sum", "size"]).reset_index()
        x.columns = ["game_id", "team", f"{lab}_s", f"{lab}_n"]
        per.append(x)
    pg = per[0].merge(per[1], on=["game_id", "team"]).merge(tg[["game_id", "team", "season"]], on=["game_id", "team"])
    tot = pg.groupby(["season", "team"])[["off_s", "off_n", "def_s", "def_n"]].transform("sum")
    pg["net_full"] = tot.off_s / tot.off_n - tot.def_s / tot.def_n
    pg["net_x"] = ((tot.off_s - pg.off_s) / (tot.off_n - pg.off_n)
                   - (tot.def_s - pg.def_s) / (tot.def_n - pg.def_n))          # season average without this game
    cl = tg[(tg.game_type == "REG") & tg.one_score & (tg.margin != 0) & tg.season.between(PBP_FIRST + 1, SEASON)]
    feats = pg[["game_id", "team", "net_full", "net_x"]]
    cl = cl.merge(feats, on=["game_id", "team"]).merge(
        feats.rename(columns={"team": "opp", "net_full": "o_full", "net_x": "o_x"}), on=["game_id", "opp"])
    cl["d_full"], cl["d_x"] = cl.net_full - cl.o_full, cl.net_x - cl.o_x
    tr = cl[cl.season.isin(FIT) & (cl.home == 1)]
    den = cl[cl.game_id.isin(games.game_id) & (cl.team == TEAM)]
    y = (tr.margin > 0).astype(int).values

    def fit(col):
        return LogisticRegression(C=1e6, max_iter=1000, fit_intercept=False).fit(tr[["site", col]].values, y)

    m_full, m_x = fit("d_full"), fit("d_x")
    full = float(m_full.predict_proba(den[["site", "d_full"]].values)[:, 1].sum())
    assert len(tr) == cgm["n_games"] and abs(full - cgm["A"]["den_exp_wins"]) < 1e-6, "leave-out check: model A mismatch"
    p_x = m_x.predict_proba(den[["site", "d_x"]].values)[:, 1]
    return {"n_games": len(tr), "full": full,
            "den_removed": float(m_full.predict_proba(den[["site", "d_x"]].values)[:, 1].sum()),
            "all_removed_refit": float(p_x.sum()),
            "p_at_least_actual": poisson_binomial_tail(int((den.win == 1).sum()), p_x),
            "slope_full": float(m_full.coef_[0][1]), "slope_refit": float(m_x.coef_[0][1])}


def late_game_benchmark(tg: pd.DataFrame, pbp: pd.DataFrame, bk: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Fourth-quarter and overtime EPA (offence plus defence) of the winning side in every one-score win.

    Same rules as bucket_epa and the same data for every team: turnovers, kicks and special teams are left out.
    These are games the team won, so the comparison shows how well they played late in them, not a lasting skill."""
    p = pbp[pbp.epa.notna() & pbp.posteam.notna() & (pbp.season_type == "REG") & (pbp.qtr >= 4)]
    st = (p.special_teams_play == 1) | p.play_type.isin(["field_goal", "extra_point", "punt", "kickoff"])
    to = (p.interception == 1) | (p.fumble_lost == 1)
    p = p[~st & ~to]
    w = tg[(tg.game_type == "REG") & tg.one_score & (tg.margin > 0)
           & tg.season.between(FIT.start, SEASON)][["game_id", "season", "team"]]
    p = p[["game_id", "posteam", "epa"]].merge(w[["game_id", "team"]], on="game_id")
    p["w_epa"] = np.where(p.posteam == p.team, p.epa, -p.epa)
    g = w.merge(p.groupby("game_id").w_epa.sum().rename("late").reset_index(), on="game_id", how="left")
    g["late"] = g.late.fillna(0.0)
    hist = g[g.season.isin(FIT)]
    den = g[(g.season == SEASON) & (g.team == TEAM)]
    wins = games[games.result == "W"]
    own = (bk["Q4/OT offence"] + bk["Q4/OT defence"]).loc[wins.game]          # the published per-game split
    assert abs(own.sum() - den.late.sum()) < 0.01, "late-game benchmark doesn't match the per-game split"
    by_team = hist.groupby(["season", "team"]).late.agg(["mean", "size"]).reset_index()
    big = by_team[by_team["size"] >= 9].sort_values("mean", ascending=False)
    top2 = own.nlargest(2)
    low = own.idxmin()
    others = bk.loc[low, ["Turnovers", "Special teams & kicks", "Q1–Q3 plays"]]
    return {
        "n_wins": len(hist), "league_mean": float(hist.late.mean()), "league_share_positive": float((hist.late > 0).mean()),
        "den_n": len(own), "den_mean": float(own.mean()), "den_total": float(own.sum()),
        "den_positive": int((own > 0).sum()), "top2_share": float(top2.sum() / own.sum()), "top2": list(top2.index),
        "n_big": len(big), "big_above_den": int((big["mean"] >= own.mean()).sum()),
        "big_best": {"team": big.iloc[0].team, "season": int(big.iloc[0].season), "mean": float(big.iloc[0]["mean"])},
        "lowest": {"game": low, "late": float(own[low]), "other_bucket": others.idxmax(), "other_value": float(others.max())},
        "by_game": {k: float(v) for k, v in own.items()},
    }


def matched_teams(ts: pd.DataFrame, epa: pd.DataFrame, k: int = 10):
    """The k team-seasons (2010-2024) most like Denver 2025 on efficiency, points and close-game record."""
    cols = ["net_epa", "pd_pg", "os_win_pct", "win_pct"]
    t = ts.merge(epa, on=["team", "season"]).assign(pd_pg=lambda d: (d.pf - d.pa) / d.games)
    nxt = t[["team", "season", "wins", "games", "os_wins", "os_games"]].assign(season=lambda d: d.season - 1)
    pool = t[t.season.isin(FIT)].merge(nxt, on=["team", "season"], suffixes=("", "_next")).dropna(subset=cols)
    den = t.loc[(t.team == TEAM) & (t.season == SEASON), cols].iloc[0].astype(float)
    sd = pool[cols].std()
    pool["distance"] = np.sqrt((((pool[cols] - den) / sd) ** 2).sum(axis=1))
    near = pool.nsmallest(k, "distance").copy()
    near["wins17"] = near.wins / near.games * 17
    near["wins17_next"] = near.wins_next / near.games_next * 17
    summary = {
        "k": k, "wins17": float(near.wins17.mean()), "wins17_next": float(near.wins17_next.mean()),
        "next_min": float(near.wins17_next.min()), "next_max": float(near.wins17_next.max()),
        "os_pct": float(near.os_wins.sum() / near.os_games.sum()),
        "os_pct_next": float(near.os_wins_next.sum() / near.os_games_next.sum()),
        "fewer_next": int((near.wins17_next < near.wins17).sum()),
    }
    return near, summary


def os_counts(tg: pd.DataFrame, threshold: int) -> pd.DataFrame:
    reg = tg[(tg.game_type == "REG") & (tg.margin.abs() <= threshold)]
    return reg.groupby(["team", "season"]).agg(g=("win", "size"), w=("win", "sum")).reset_index()


def robustness(tg: pd.DataFrame, ts: pd.DataFrame, epa: pd.DataFrame, den: pd.Series) -> dict:
    out = {"thresholds": [], "windows": [], "rolling": {}, "specs": []}
    base = ts[["team", "season"]]
    m = ts.merge(epa, on=["team", "season"])
    for t in (3, 7, 8, 10):   # alternative definitions of a close game
        c = base.merge(os_counts(tg, t), on=["team", "season"], how="left").fillna(0)
        c["pct"] = c.w / c.g.replace(0, np.nan)
        nx = c.assign(season=c.season - 1)
        pr = c.merge(nx, on=["team", "season"], suffixes=("", "_n"))
        pr = pr[pr.season.between(HIST_FIRST, SEASON - 1)].dropna(subset=["pct", "pct_n"])
        f = m.merge(c, on=["team", "season"])
        fo = f[f.season.isin(FIT) & (f.g > 0)]
        a, b, _ = ols(fo.net_epa.values, fo.pct.values, fo.g.values)
        d = c[(c.team == TEAM) & (c.season == SEASON)].iloc[0]
        p = float(a + b * den.net_epa)
        out["thresholds"].append({
            "points": t, "den_record": record(d.w, int(d.g)), "den_games": int(d.g),
            "r": float(np.corrcoef(pr.pct, pr.pct_n)[0, 1]), "n_pairs": len(pr), "exp_pct": p,
            "p_at_least": binom_tail(int(d.w), int(d.g), p) if d.g else np.nan})
    pairs = ts.merge(ts.assign(season=ts.season - 1)[["team", "season", "os_win_pct", "os_games"]],
                     on=["team", "season"], suffixes=("", "_n")).dropna(subset=["os_win_pct", "os_win_pct_n"])
    for lo, hi in ((HIST_FIRST, 2012), (2013, SEASON - 1)):   # different historical periods
        w = pairs[pairs.season.between(lo, hi)]
        hot = w[(w.os_win_pct >= 0.75) & (w.os_games >= 8)]
        out["windows"].append({
            "period": f"{lo}–{hi}", "r": float(np.corrcoef(w.os_win_pct, w.os_win_pct_n)[0, 1]), "n_pairs": len(w),
            "hot_n": len(hot), "hot_pct": float((hot.os_win_pct * hot.os_games).sum() / hot.os_games.sum()),
            "hot_pct_next": float((hot.os_win_pct_n * hot.os_games_n).sum() / hot.os_games_n.sum())})
    # Historical check: fit on earlier seasons only, then apply to each season's own full-season efficiency.
    # The model settings are out of sample; the input is not, so this is not a preseason forecast.
    errs, gaps = [], []
    for s in range(2015, SEASON + 1):
        tr, te = m[m.season.between(PBP_FIRST, s - 1)], m[m.season == s]
        a, b, _ = ols(tr.net_epa.values, tr.win_pct.values)
        pred = (a + b * te.net_epa) * te.games
        errs.append((te.wins - pred).abs())
        if s < SEASON:
            gaps.append(te.wins - pred)
        else:
            den_pred = float(pred[te.team == TEAM].iloc[0])
    gaps = pd.concat(gaps)
    out["rolling"] = {"mae": float(pd.concat(errs).mean()), "den_pred": den_pred, "den_gap": float(den.wins - den_pred),
                      "share_gap_ge": float((gaps >= den.wins - den_pred).mean()), "n": len(gaps),
                      "n_gap_ge": int((gaps >= den.wins - den_pred).sum()), "n_mae": int(sum(len(e) for e in errs))}
    # Other ways to model expected wins from efficiency
    fit = m[m.season.isin(FIT)]
    cur = m[(m.team == TEAM) & (m.season == SEASON)]
    for label, cols in (("Net EPA per play", ["net_epa"]), ("Offence and defence EPA separately", ["off_epa", "def_epa"]),
                        ("Net EPA + point differential", ["net_epa", "pd"])):
        F_ = fit.assign(pd=(fit.pf - fit.pa) / fit.games)
        X = np.column_stack([np.ones(len(F_))] + [F_[c] for c in cols])
        beta, *_ = np.linalg.lstsq(X, F_.win_pct.values, rcond=None)
        C_ = cur.assign(pd=(cur.pf - cur.pa) / cur.games)
        xd = np.r_[1.0, [float(C_[c].iloc[0]) for c in cols]]
        out["specs"].append({"model": label, "den_exp_wins": float(xd @ beta * den.games)})
    return out


def playoff_qb_notes(sched: pd.DataFrame, po: pd.DataFrame, refresh: bool) -> dict:
    """For playoff games Denver's usual starter missed: who started instead, and the injury report's reason."""
    den = sched[(sched.season == SEASON) & ((sched.home_team == TEAM) | (sched.away_team == TEAM))]
    qb = pd.Series(np.where(den.home_team == TEAM, den.home_qb_name, den.away_qb_name), index=den.game_id)
    usual = qb[den.set_index("game_id").game_type == "REG"].mode().iloc[0]
    inj = cached(f"injuries_{SEASON}", lambda: nfl.load_injuries(SEASON).to_pandas()[
        ["game_type", "week", "team", "full_name", "report_status", "report_primary_injury"]], refresh)
    notes = {}
    for r in po.itertuples():
        starter = qb.get(r.game_id)
        if starter and starter != usual:
            rep = inj[(inj.team == TEAM) & (inj.week == r.week) & (inj.full_name == usual)]
            why = ""
            if len(rep) and pd.notna(rep.report_status.iloc[0]):
                hurt = str(rep.report_primary_injury.iloc[0]).lower() if pd.notna(rep.report_primary_injury.iloc[0]) else ""
                why = (f" {usual} was listed as {str(rep.report_status.iloc[0]).lower()} on the injury report"
                       + (f" ({hurt})" if hurt else "") + ".")
            notes[r.game_id] = f"{starter} started at quarterback in place of {usual}.{why}"
    return notes


def compare_seasons(tg, pbp, sm, luck_by_season, close, close_luck, years=(2024, 2025)) -> pd.DataFrame:
    """Denver season vs season: overall quality, late-game play, and what decided the close games."""
    rows = {}
    for yr in years:
        reg = pbp[(pbp.season == yr) & (pbp.season_type == "REG")]
        s = scrimmage(reg)
        g = tg[(tg.team == TEAM) & (tg.season == yr) & (tg.game_type == "REG")]
        os_ = g[g.one_score]
        sm_ = sm[(sm.team == TEAM) & (sm.season == yr)].iloc[0]
        go = reg[(reg.posteam == TEAM) & (reg.down == 4) & reg.play_type.isin(["pass", "run"])]
        bk, games = close[yr], close_luck[yr]
        n_close = len(games)
        lk = luck_by_season[(luck_by_season.team == TEAM) & (luck_by_season.season == yr)].luck
        rows[yr] = {
            "Record (one-score)": f"{record(g.win.sum(), len(g))} ({record(os_.win.sum(), len(os_))})",
            "Point differential": f"{int(g.margin.sum()):+d}",
            "Net EPA per play": f"{sm_.net_epa:+.3f}",
            "Offence EPA per play (Q4/OT)": f"{s[(s.posteam == TEAM) & (s.qtr >= 4)].epa.mean():+.3f}",
            "Defence EPA allowed per play (Q4/OT)": f"{sm_.q4_def_epa:+.3f}",
            "QB EPA per dropback, late & close": f"{sm_.late_close_dropback_epa:+.3f}",
            "Turnover margin per game": f"{sm_.to_margin_pg:+.2f}",
            "Share of all fumbles recovered": pct(sm_.fumble_recovery_rate),
            "Own FGs vs expected (per 100)": f"{100 * sm_.fg_over_exp:+.1f}",
            "Opponents' FGs vs expected (per 100)": f"{100 * sm_.opp_fg_over_exp:+.1f}",
            "Chance-play luck, season (wins)": f"{float(lk.iloc[0]):+.2f}" if len(lk) else "n/a",
            "4th-down tries (converted)": f"{len(go)} ({int((go.fourth_down_converted == 1).sum())})",
            "Close games: EPA per game, Q4/OT offence + defence":
                f"{(bk['Q4/OT offence'] + bk['Q4/OT defence']).sum() / max(n_close, 1):+.1f}",
            "Close games: EPA per game, turnovers + kicks":
                f"{(bk['Turnovers'] + bk['Special teams & kicks']).sum() / max(n_close, 1):+.1f}",
            "Close games: chance-play luck per game (WP pts)":
                f"{100 * games.luck_total.sum() / max(n_close, 1):+.0f}",
            "Games decided by 3 points or fewer": f"{int((g.margin.abs() <= 3).sum())} ({record(g[g.margin.abs() <= 3].win.sum(), int((g.margin.abs() <= 3).sum()))})",
        }
    return pd.DataFrame(rows).rename(columns=str).rename_axis("Stat").reset_index()


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
import textwrap                                         # noqa: E402
import matplotlib                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.patches import Rectangle                # noqa: E402

# Dark theme shared with the Insularity forecast site and the team analytics page: charts sit on the card surface
# (#141a25) over the page background (#0b0f17). Broncos orange is kept for Denver; blue is the site's series blue.
ORANGE, BLUE, HEAD = "#FB4F14", "#3987e5", "#e8ecf3"   # HEAD = chart titles and reference lines
YELLOW, AQUA = "#eda100", "#1baf7a"                     # checked for colour-blind separation with the two above
GRAY, GRID, INK, MUTED, SURFACE = "#8a94a6", "#283142", "#e8ecf3", "#aab3c3", "#141a25"
PANEL = "#1b2230"                                       # raised tiles and shaded bands inside a chart
BUCKET_COLORS = dict(zip(BUCKETS, [YELLOW, AQUA, ORANGE, BLUE, GRAY]))

# Every chart is drawn twice: a desktop version (1400px wide) and a phone version (~800px wide,
# single column where needed, no text smaller than 10.5pt). The web page picks one with <picture>.
LAYOUTS = {
    "desktop": dict(phone=False, width=7.0, dpi=200, title_fs=15.5, title_wrap=46, sub_wrap=80, suffix=""),
    "phone": dict(phone=True, width=3.8, dpi=210, title_fs=14.0, title_wrap=27, sub_wrap=46, suffix="_phone"),
}
L = dict(LAYOUTS["desktop"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12.5, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def fs(size: float) -> float:
    """Font size, with a floor on phone versions so nothing shrinks below ~13px on screen."""
    return max(size, 10.5) if L["phone"] else size


def game_label(g: str, r) -> str:
    if L["phone"]:  # "Wk 13 @ WAS" -> "Wk13 WAS"
        g = g.replace("Wk ", "Wk").replace(" vs ", " ").replace(" @ ", " ")
    return f"{g}  {r.result} {r.den_pts}-{r.opp_pts}"


def frame(plot_h: float, title: str, subtitle: str, nrows=1, ncols=1, **kw):
    """Figure with a left-aligned takeaway title, a subtitle and a data credit."""
    t = textwrap.fill(title, L["title_wrap"])
    s = textwrap.fill(subtitle, L["sub_wrap"])
    tl, sl = t.count("\n") + 1, s.count("\n") + 1
    th = L["title_fs"] / 72 * 1.2
    head = th * tl + 0.22 * sl + 0.45
    foot = 0.75
    h = head + plot_h + foot
    fig, axes = plt.subplots(nrows, ncols, figsize=(L["width"], h), squeeze=False, **kw)
    fig.subplots_adjust(top=1 - head / h, bottom=foot / h, left=0.08, right=0.96)
    fig.text(0.03, 1 - 0.15 / h, t, fontsize=L["title_fs"], fontweight="bold", color=HEAD, va="top",
             linespacing=1.15)
    fig.text(0.03, 1 - (0.25 + th * tl) / h, s, fontsize=10.5, color=MUTED, va="top", linespacing=1.3)
    fig.text(0.03, 0.12 / h, "Data: nflverse (nflreadpy)", fontsize=fs(9), color=MUTED)
    return fig, axes


def save(fig, name: str):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}{L['suffix']}.png", dpi=L["dpi"], facecolor=SURFACE)
    plt.close(fig)


def chart_expected(den: pd.Series):
    n = int(den.os_games)
    if L["phone"]:
        labels = ["Wins: from points", "Wins: from efficiency", f"Close wins: efficiency ({n} games)",
                  f"Close wins: coin flips ({n} games)"]
    else:
        labels = ["Season wins expected from points scored & allowed",
                  "Season wins expected from efficiency (EPA per play)",
                  f"Close wins expected for a team this efficient ({n} games)",
                  f"Close wins expected from coin flips ({n} games)"]
    vals = [(den.pyth_wins, den.wins), (den.epa_wins, den.wins), (den.exp_os_pct * n, den.os_wins),
            (0.5 * n, den.os_wins)]
    rows = [(lab, e, a) for lab, (e, a) in zip(labels, vals)]
    gap = den.wins - (den.pyth_wins + den.epa_wins) / 2
    fig, ax = frame(4.0, f"Denver won about {gap:.0f} more games than their points and efficiency predicted",
                    "Gray = expected wins, orange = actual wins. 2025 regular season (17 games).")
    ax = ax[0, 0]
    for i, (label, exp, act) in enumerate(rows[::-1]):
        ax.plot([exp, act], [i, i], color=GRAY, lw=2, solid_capstyle="round", zorder=1)
        ax.scatter(exp, i, s=110, color=GRAY, edgecolor=SURFACE, linewidth=2, zorder=2,
                   label="Expected" if i == 0 else None)
        ax.scatter(act, i, s=110, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3,
                   label="Actual" if i == 0 else None)
        ax.text(exp - 0.45, i, f"{exp:.1f}", ha="right", va="center", fontsize=11, color=MUTED)
        ax.text(act + 0.45, i, f"{act:.0f}" + ("" if L["phone"] else f" (+{act - exp:.1f})"), ha="left",
                va="center", fontsize=11, color=INK, fontweight="bold")
        ax.text(0, i + 0.36, label, fontsize=10.5, color=INK, va="center")
    ax.set_yticks([])
    ax.set_xlim(0, 17.9)
    ax.set_xticks([0, 5, 10, 15] if L["phone"] else [0, 5, 10, 15, 17])
    ax.set_ylim(-0.5, len(rows) - 0.35)
    ax.set_xlabel("Wins")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.98), ncol=2, fontsize=fs(10), handletextpad=0.1,
              columnspacing=0.8)
    fig.subplots_adjust(left=0.04)
    save(fig, "1_expected_vs_actual")


def chart_timelines(games: pd.DataFrame, tl: pd.DataFrame):
    wins = games[games.result == "W"].reset_index(drop=True)
    below = int((wins.min_wp < 0.25).sum())
    ncols = 1 if L["phone"] else 2
    nrows = int(np.ceil(len(wins) / ncols))
    fig, axes = frame((1.35 if L["phone"] else 1.5) * nrows,
                      f"Denver's chance of winning fell below 25% in {below} of their {len(wins)} close wins",
                      "Denver's win probability (nflverse model) through each one-score win. "
                      "Orange dot = the lowest point. Gray line = 50%.",
                      nrows, ncols, sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.6, wspace=0.1, left=0.12 if L["phone"] else 0.07)
    xmax = 70 if (tl.t > 3600).any() else 60
    for k, ax in enumerate(axes.flat):
        ax.grid(False)
        if k >= len(wins):
            ax.axis("off")
            continue
        g = wins.iloc[k]
        t = tl[tl.game == g.game].sort_values("t", kind="stable")
        x, y = (t.t / 60).values, (100 * t.wp).values
        ax.axhline(50, color=GRAY, lw=1, zorder=0)
        ax.fill_between(x, y, color=BLUE, alpha=0.10, lw=0)
        ax.plot(x, y, color=BLUE, lw=1.8, solid_joinstyle="round")
        i = int(np.argmin(y))
        ax.scatter(x[i], y[i], s=46, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        low = y[i] < 35
        ax.text(min(max(x[i], 8), xmax - 8), y[i] + (9 if low else -9), f"low {y[i]:.0f}%", fontsize=fs(9.5),
                ha="center", va="bottom" if low else "top", color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.9))
        ax.set_title(f"{g.game}, {g.den_pts}-{g.opp_pts}" + (" (OT)" if g.overtime else ""),
                     loc="left", fontsize=10.5, pad=4)
        ax.set_ylim(0, 104)
        ax.set_xlim(0, xmax)
        ax.set_yticks([0, 50, 100], ["0", "50", "100%"], fontsize=fs(9))
        ax.set_xticks([0, 15, 30, 45, 60], ["Q1", "Q2", "Q3", "Q4", "OT"], fontsize=fs(9))
        ax.tick_params(labelbottom=True)
    save(fig, "2_win_probability_close_wins")


def chart_history(pairs: pd.DataFrame, big: pd.DataFrame, hs: dict, den_now: pd.Series, live: pd.Series):
    both = pairs.dropna(subset=["os_win_pct", "os_win_pct_next"])
    jit = np.random.default_rng(1).uniform(-1.2, 1.2, (2, len(both)))
    nxt = 100 * hs["big_os_pct_next"]
    fig, ax = frame(5.0 if L["phone"] else 5.6,
                    f"Close-game success barely carries over: teams with 9+ close wins won {nxt:.0f}% of close "
                    "games the next year",
                    f"Every team-season {HIST_FIRST}–{SEASON - 1}: one-score win % that season vs the next "
                    f"(n = {hs['n_pairs_os']} pairs, correlation r = {hs['r_os']:.2f}). Points are jittered slightly.")
    ax = ax[0, 0]
    ax.scatter(100 * both.os_win_pct + jit[0], 100 * both.os_win_pct_next + jit[1], s=14, color=GRAY,
               alpha=0.45, lw=0, label="All teams")
    ax.scatter(100 * big.os_win_pct, 100 * big.os_win_pct_next, s=70, color=BLUE, edgecolor=SURFACE,
               linewidth=2, zorder=3, label=f"9+ close wins ({hs['n_big']} teams)")
    for r in big[big.os_wins >= 11].itertuples():
        ax.annotate(f"{r.team} {r.season}", (100 * r.os_win_pct, 100 * r.os_win_pct_next),
                    xytext=(-8, -6 if L["phone"] else 0), textcoords="offset points", ha="right",
                    va="top" if L["phone"] else "center", fontsize=fs(10))
    x, y = 100 * den_now.os_win_pct, 100 * live.os_win_pct
    ax.scatter(x, y, s=130, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=4,
               label=f"Denver 2025 → {LIVE} so far")
    ax.annotate(f"DEN 2025 → {LIVE}: {int(live.os_wins)}-{int(live.os_games - live.os_wins)} in\n"
                f"close games ({record(live.wins, int(live.games))} overall)", (x, y), xytext=(-12, -2),
                textcoords="offset points", ha="right", va="top", fontsize=fs(10), fontweight="bold")
    ax.axhline(50, color=MUTED, lw=1)
    ax.plot([70, 101], [nxt] * 2, color=BLUE, lw=2, label=f"9+ teams, next year: {nxt:.0f}%" if L["phone"] else None)
    if not L["phone"]:
        ax.text(69, nxt, f"9+ teams, next year: {nxt:.0f}%", ha="right", va="center", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))
    ax.set_xlim(-4, 104)
    ax.set_ylim(-4, 108)
    ticks, tl_ = [0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"]
    if L["phone"]:
        ticks, tl_ = [0, 50, 100], ["0%", "50%", "100%"]
    ax.set_xticks(ticks, tl_)
    ax.set_yticks(ticks, tl_)
    ax.set_xlabel("One-score win % this season")
    ax.set_ylabel("Next season")
    if L["phone"]:
        fig.legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.02, 0.045), ncol=1,
                   fontsize=fs(10), handletextpad=0.4, handlelength=1.2)
        fig.subplots_adjust(left=0.2, bottom=fig.subplotpars.bottom + 0.16)
    else:
        ax.legend(loc="upper left", fontsize=10, markerscale=0.9, handletextpad=0.2)
        fig.subplots_adjust(left=0.13)
    save(fig, "3_history_close_wins_next_season")


def chart_decided(games: pd.DataFrame, bk: pd.DataFrame, q4: float, lost: float):
    order = games.game.tolist()[::-1]
    b = bk.loc[order]
    fig, ax = frame(6.6, f"Fourth quarters won the close wins (+{q4:.0f} EPA); turnovers and kicks "
                         f"cost Denver {abs(lost):.0f}",
                    "Denver's expected points added (EPA) in each one-score game, split into five parts that "
                    "add up to the net (white dot). Right of zero helped Denver.")
    ax = ax[0, 0]
    y = np.arange(len(b))
    for sign in (1, -1):
        left = np.zeros(len(b))
        for col in BUCKETS:
            v = b[col].values
            v = np.where(np.sign(v) == sign, v, 0)
            ax.barh(y, v, left=left, height=0.62, color=BUCKET_COLORS[col], edgecolor=SURFACE,
                    linewidth=1.5, label=col if sign == 1 else None)
            left += v
    ax.scatter(b.sum(axis=1), y, s=34, color=INK, zorder=4, edgecolor=SURFACE, linewidth=1.2, label="Net EPA")
    res = games.set_index("game").loc[order]
    ax.set_yticks(y, [game_label(g, r) for g, r in res.iterrows()], fontsize=10.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("EPA for Denver (≈ points)")
    ax.grid(axis="y", visible=False)
    legend_h = 0.11 if L["phone"] else 0.065
    fig.subplots_adjust(left=0.42 if L["phone"] else 0.34, top=fig.subplotpars.top - legend_h)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.02, fig.subplotpars.top + legend_h), ncol=2 if L["phone"] else 3,
               fontsize=fs(9.5), handlelength=1, columnspacing=0.8, handletextpad=0.4)
    save(fig, "4_what_decided_each_close_game")


def chart_late(games: pd.DataFrame, bk: pd.DataFrame):
    """Late-game EPA in each close win: the two Q4/OT buckets of the split above, added together."""
    w = games[games.result == "W"]
    order = w.game.tolist()[::-1]
    res = w.set_index("game").loc[order]
    v = (bk["Q4/OT offence"] + bk["Q4/OT defence"]).loc[order]
    pos = int((v > 0).sum())
    fig, ax = frame(5.0, f"Late play helped in {pos} of the {len(v)} close wins and hurt in the other {len(v) - pos}",
                    "Denver's fourth-quarter and overtime EPA (offence plus defence) in each close win. "
                    "Turnovers, kicks and special teams are counted separately.")
    ax = ax[0, 0]
    y = np.arange(len(v))
    ax.barh(y, v, height=0.55, color=np.where(v >= 0, ORANGE, BLUE), edgecolor=SURFACE, linewidth=1.5)
    pad = 0.02 * (v.max() - v.min())
    for yi, val in zip(y, v):
        ax.text(val + (pad if val >= 0 else -pad), yi, f"{val:+.1f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=fs(10), color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [game_label(gm, r) for gm, r in res.iterrows()], fontsize=10.5)
    ax.set_xlim(v.min() - (9 if L["phone"] else 5), v.max() + (9 if L["phone"] else 5))
    ax.set_xlabel("Q4/OT EPA (≈ points)" if L["phone"] else "Fourth-quarter and overtime EPA for Denver (≈ points)")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.42 if L["phone"] else 0.34)
    save(fig, "12_late_epa_close_wins")


def chart_luck(g: pd.DataFrame):
    order = g.game.tolist()[::-1]
    d = g.set_index("game").loc[order]
    v = 100 * d.luck_total
    best = v[d.result == "W"].max()
    fig, ax = frame(5.8, "No close win hinged on lucky bounces: chance plays never added more than "
                         f"{best:+.0f} points of win probability",
                    "Win probability Denver gained (orange) or lost (blue) on chance plays (fumble recoveries, "
                    "opponents' kicks, interception-worthy throws, 4th-down tries) compared with their "
                    "normal rates. 100 points is about 1 win.")
    ax = ax[0, 0]
    y = np.arange(len(d))
    ax.barh(y, v, height=0.55, color=np.where(v >= 0, ORANGE, BLUE), edgecolor=SURFACE, linewidth=1.5)
    for yi, val in zip(y, v):
        ax.text(val + (2 if val >= 0 else -2), yi, f"{val:+.0f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=fs(10), color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    for x in (50, -50):
        ax.axvline(x, color=GRAY, lw=1.2)
    ax.text(52, -0.4, "Decides\na win" if L["phone"] else "Enough luck to\nhave decided\na win",
            fontsize=fs(9.5), color=MUTED, va="bottom")
    if L["phone"]:
        ax.text(-78, -0.4, "…or a\nloss", fontsize=fs(9.5), color=MUTED, va="bottom", ha="left")
    else:
        ax.text(-52, -0.4, "…or a\nloss", fontsize=fs(9.5), color=MUTED, va="bottom", ha="right")
    ax.set_yticks(y, [game_label(gm, r) for gm, r in d.iterrows()], fontsize=10.5)
    ax.set_xlim(-80, 108 if L["phone"] else 85)
    if L["phone"]:
        ax.set_xticks([-50, 0, 50])
    ax.set_xlabel("WP points vs expected" if L["phone"] else "Win-probability points: actual minus expected")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.42 if L["phone"] else 0.34)
    save(fig, "5_luck_per_close_game")


def chart_repeat(sig: pd.DataFrame):
    s = sig.sort_values("year_to_year_r")
    fig, ax = frame(5.6 if L["phone"] else 4.8, "Only overall efficiency carries over well from one season to the next",
                    f"How well each team stat in one season predicts the same stat the next season "
                    f"(correlation r, {FIT.start}–{FIT.stop - 1}, n = {int(s.n_pairs.iloc[0])} pairs). "
                    "Right: Denver's 2025 rank out of 32.")
    ax = ax[0, 0]
    y = np.arange(len(s))
    ax.barh(y, s.year_to_year_r, height=0.55, color=[ORANGE if m == "net_epa" else BLUE for m in s.metric])
    for yi, r in zip(y, s.itertuples()):
        ax.text(r.year_to_year_r + 0.01, yi, f"{r.year_to_year_r:.2f}", va="center", fontsize=fs(10))
        ax.text(0.66, yi, f"#{r.den_rank_2025}", va="center", ha="right", fontsize=10.5, fontweight="bold")
    ax.text(0.66, len(s) - 0.4, "DEN rank", ha="right", fontsize=fs(9.5), color=MUTED)
    ax.set_yticks(y, [textwrap.fill(lbl.split(" (")[0], 16 if L["phone"] else 28) for lbl in s.label],
                  fontsize=10.5 if L["phone"] else 10)
    ax.set_xlim(0, 0.67)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xlabel("Year-to-year r" if L["phone"] else "Year-to-year correlation r")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.46 if L["phone"] else 0.38)
    save(fig, "6_what_repeats")


VERDICT_COLS = [("Points to SKILL", BLUE), ("Points to LUCK", ORANGE)]
LUCK_NOTE = "“Luck” here means results that don’t repeat from one season to the next."


def chart_verdict(verdict: str, skill: list[str], luck: list[str]):
    phone = L["phone"]
    wrap = 40 if phone else 33
    vt = textwrap.fill(verdict, 27 if phone else 48)
    vfs = 14.5 if phone else 16
    note = textwrap.fill(LUCK_NOTE, 46 if phone else 80)
    line = 0.19

    def col_h(items):
        return sum((line * (textwrap.fill(i, wrap).count("\n") + 1) + 0.2) for i in items) + 0.45

    head = 0.55 + vfs / 72 * 1.2 * (vt.count("\n") + 1) + 0.25 * (note.count("\n") + 1) + 0.55
    body = col_h(skill) + col_h(luck) if phone else max(col_h(skill), col_h(luck))
    h = head + body + 0.5
    fig = plt.figure(figsize=(L["width"], h))
    fig.text(0.04, 1 - 0.25 / h, "VERDICT", fontsize=11, color=MUTED, va="top", fontweight="bold")
    fig.text(0.04, 1 - 0.55 / h, vt, fontsize=vfs, fontweight="bold", color=HEAD, va="top", linespacing=1.2)
    fig.text(0.04, 1 - (head - 0.55) / h, note, fontsize=fs(10), color=MUTED, va="bottom", style="italic")
    top = 1 - head / h
    for k, ((title, color), items) in enumerate(zip(VERDICT_COLS, (skill, luck))):
        x, w = (0.04, 0.92) if phone else (0.04 + 0.48 * k, 0.44)
        if phone and k == 1:
            top -= col_h(skill) / h
        fig.patches.append(Rectangle((x, top + 0.02 / h), w, 0.05 / h, color=color, transform=fig.transFigure))
        fig.text(x, top + 0.12 / h, title, fontsize=13, fontweight="bold", color=INK)
        yy = top - 0.12 / h
        for it in items:
            txt = textwrap.fill(it, wrap)
            fig.text(x, yy, "●", fontsize=8, color=color, va="top")
            fig.text(x + (0.05 if phone else 0.03), yy + 0.02 / h, txt, fontsize=10.5, color=INK, va="top",
                     linespacing=1.3)
            yy -= (line * (txt.count("\n") + 1) + 0.2) / h
    fig.text(0.04, 0.2 / h, "Data: nflverse (nflreadpy)." + ("" if phone else " Every number is computed in analysis.py."),
             fontsize=fs(9), color=MUTED)
    save(fig, "7_verdict")


def chart_game_log(log: pd.DataFrame):
    d = log.iloc[::-1].reset_index(drop=True)
    wins = log[log.result == "W"]
    close_w = int(wins.one_score.sum())
    fig, ax = frame(6.4, f"{record((log.result == 'W').sum(), len(log))}, but {close_w} of the {len(wins)} wins came "
                         f"by {ONE_SCORE} points or fewer",
                    "Final margin of every 2025 regular-season game. Shaded band = one-score games. "
                    "Opponent's season efficiency rank (of 32) in brackets.")
    ax = ax[0, 0]
    y = np.arange(len(d))
    ax.axvspan(-ONE_SCORE, ONE_SCORE, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.barh(y, d.margin, height=0.6, color=np.where(d.result == "W", ORANGE, BLUE), edgecolor=SURFACE, linewidth=1.5)
    for yi, r in zip(y, d.itertuples()):
        ax.text(r.margin + (0.8 if r.margin >= 0 else -0.8), yi, f"{int(r.pf)}-{int(r.pa)}", va="center",
                ha="left" if r.margin >= 0 else "right", fontsize=fs(9.5), color=INK)
    lab = [(g.replace("Wk ", "Wk").replace(" vs ", " ").replace(" @ ", " @") if L["phone"] else g) + f" (#{r})"
           for g, r in zip(d.game, d.opp_rank)]
    ax.set_yticks(y, lab, fontsize=10.5 if L["phone"] else 10)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlim(-30 if L["phone"] else -22, 33)
    ax.set_xlabel("Final margin (points)" if L["phone"] else "Denver's final margin (points)")
    ax.grid(axis="y", visible=False)
    handles = [Rectangle((0, 0), 1, 1, color=ORANGE), Rectangle((0, 0), 1, 1, color=BLUE),
               Rectangle((0, 0), 1, 1, color=GRID)]
    labels = ["Win", "Loss", "One-score band"]
    if L["phone"]:
        fig.subplots_adjust(left=0.44, bottom=fig.subplotpars.bottom + 0.04)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3, fontsize=fs(9.5),
                   handlelength=1, columnspacing=1)
    else:
        ax.legend(handles, labels, loc="upper right", fontsize=9.5, handlelength=1)
        fig.subplots_adjust(left=0.26)
    save(fig, "8_game_by_game")


def chart_win_range(wr: dict):
    dist = pd.Series(wr["sim_dist"]).sort_index()
    act = int(wr["actual"])
    lo, hi = wr["sim_80"]
    fig, ax = frame(4.2, f"Denver's underlying strength points to {lo:.0f}–{hi:.0f} wins; {act} or more happened "
                         f"in {pct(wr['sim_p_actual'])} of simulated seasons",
                    f"{N_SIMS:,} simulated 2025 seasons. Each game is drawn from both teams' season-long efficiency, "
                    "home field and normal game-to-game variation.")
    ax = ax[0, 0]
    ax.bar(dist.index, 100 * dist.values, width=0.7, color=[ORANGE if k == act else GRAY for k in dist.index],
           edgecolor=SURFACE, linewidth=1.5)
    for k, v in dist.items():
        if v >= 0.01:
            ax.text(k, 100 * v + 0.4, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=fs(9), color=MUTED)
    top = 100 * dist.max() + 6
    ax.annotate("", xy=(lo - 0.35, top), xytext=(hi + 0.35, top),
                arrowprops=dict(arrowstyle="|-|", color=BLUE, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text((lo + hi) / 2, top + 1.2, f"10th–90th percentile: {lo:.0f}–{hi:.0f} wins", ha="center", va="bottom",
            fontsize=fs(10), color=INK)
    ax.text(act + 0.45, 100 * dist.get(act, 0) + 1.5, f"Actual: {act}", ha="left", va="bottom", fontsize=fs(10.5),
            fontweight="bold", color=INK)
    ax.set_xticks(range(int(dist.index.min()), int(dist.index.max()) + 1, 2 if L["phone"] else 1))
    ax.set_ylim(0, top + 6)
    ax.set_yticks([0, 10, 20], ["0", "10", "20%"])
    ax.set_xlabel("Wins in the season")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.12 if L["phone"] else 0.08)
    save(fig, "9_win_range")


def chart_two_seasons(tg: pd.DataFrame, years=(2024, 2025)):
    fig, ax = frame(3.2, "Same coach and quarterback, opposite close-game results: "
                         + ", ".join(f"{record(*_os(tg, y))} in {y}" for y in years),
                    "Every regular-season game's final margin. Shaded band = one-score games "
                    f"({ONE_SCORE} points or fewer). Orange = win, blue = loss.")
    ax = ax[0, 0]
    ax.axvspan(-ONE_SCORE, ONE_SCORE, color=GRID, alpha=0.6, lw=0, zorder=0)
    for i, yr in enumerate(years[::-1]):
        g = tg[(tg.team == TEAM) & (tg.season == yr) & (tg.game_type == "REG")].sort_values("margin")
        seen, counts = {}, g.margin.value_counts()
        for mgn, w in zip(g.margin, g.win):   # stack games with the same margin vertically
            k = seen.get(mgn, 0)
            seen[mgn] = k + 1
            ax.scatter(mgn, i + (k - (counts[mgn] - 1) / 2) * 0.18, s=70, color=ORANGE if w == 1 else BLUE,
                       edgecolor=SURFACE, linewidth=1.5, zorder=3)
    labels = [f"{y}\n{record(*_rec(tg, y))}" for y in years[::-1]]
    ax.set_yticks(range(len(years)), labels, fontsize=11)
    ax.set_ylim(-0.6, len(years) - 0.4)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlim(-30, 30)
    ax.set_xlabel("Denver's final margin (points)")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.2 if L["phone"] else 0.12)
    save(fig, "10_2024_vs_2025")


def chart_trajectory(traj: pd.DataFrame, seasons: pd.DataFrame):
    ys = sorted(traj.season.unique())
    sn = seasons.set_index("season")
    recs = [sn.loc[y, "os_record"] for y in ys]
    slipped = sn.loc[ys[-1], "net_epa"] < sn.loc[SEASON, "net_epa"]
    fig, ax = frame(3.6, f"Close-game records went {' → '.join(recs)}; "
                         + ("efficiency has slipped since 2025" if slipped else "efficiency rose too"),
                    "Each dot is one regular-season game: Denver's net EPA per play (offence minus defence). "
                    "Orange = one-score win, blue = one-score loss, gray = other games. Line = rolling 5-game "
                    "average; dashed = season average.")
    ax = ax[0, 0]
    gap, x0 = 3, 0
    ax.axhline(0, color=MUTED, lw=1)
    top = traj.den_net_epa.max()
    for y in ys:
        d = traj[traj.season == y].reset_index(drop=True)
        x = x0 + np.arange(len(d))
        close = d.one_score.values
        col = np.where(~close, GRAY, np.where(d.result == "W", ORANGE, BLUE))
        ax.scatter(x, d.den_net_epa, s=np.where(close, 46 if L["phone"] else 60, 22), color=col,
                   edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.plot(x, d.rolling5, color=HEAD, lw=2.2, zorder=4)
        ax.hlines(sn.loc[y, "net_epa"], x[0] - 0.4, x[-1] + 0.4, color=HEAD, lw=1.2, ls=(0, (3, 2)), zorder=2)
        lab = f"{y}{' (so far)' if y == LIVE else ''}\n{sn.loc[y, 'record']}, close {sn.loc[y, 'os_record']}"
        if L["phone"]:
            lab = f"{y}\n{sn.loc[y, 'record']}\nclose {sn.loc[y, 'os_record']}"
        ax.text((x[0] + x[-1]) / 2, top + 0.08, lab, ha="center", va="bottom", fontsize=fs(9.5), color=INK,
                linespacing=1.25)
        x0 = x[-1] + gap
    lo = traj.den_net_epa.min()
    ax.set_ylim(lo - 0.05, top + (0.42 if L["phone"] else 0.32))
    ticks = np.arange(np.ceil(lo / 0.2) * 0.2, top + 0.001, 0.2)   # no ticks up among the season labels
    ax.set_yticks(ticks, [f"{t:+.1f}" if abs(t) > 1e-9 else "0" for t in ticks])
    ax.set_xlim(-1, x0 - gap + 1)
    ax.set_xticks([])
    ax.set_ylabel("Net EPA per play")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.2 if L["phone"] else 0.11)
    save(fig, "11_denver_trajectory")


def _rec(tg, yr):
    g = tg[(tg.team == TEAM) & (tg.season == yr) & (tg.game_type == "REG")]
    return g.win.sum(), len(g)


def _os(tg, yr):
    g = tg[(tg.team == TEAM) & (tg.season == yr) & (tg.game_type == "REG") & tg.one_score]
    return g.win.sum(), len(g)


def chart_card(verdict: str, tiles: list[tuple[str, str]]):
    """1200x630 link-preview image (Open Graph / Twitter) built from the verdict."""
    fig = plt.figure(figsize=(6.0, 3.15))
    fig.patches.append(Rectangle((0, 0.965), 1, 0.035, color=ORANGE, transform=fig.transFigure))
    fig.text(0.05, 0.89, "BRONCOS 2025: LUCK OR SKILL?", fontsize=10, color=ORANGE, fontweight="bold", va="top")
    fig.text(0.05, 0.80, textwrap.fill(verdict, 52), fontsize=12.5, color=HEAD, fontweight="bold", va="top",
             linespacing=1.2)
    for k, (v, lab) in enumerate(tiles):
        x = 0.05 + k * 0.31
        fig.patches.append(Rectangle((x, 0.13), 0.28, 0.27, color=PANEL, transform=fig.transFigure))
        fig.text(x + 0.02, 0.36, v, fontsize=15, color=HEAD, fontweight="bold", va="top")
        fig.text(x + 0.02, 0.235, textwrap.fill(lab, 24), fontsize=7.5, color=MUTED, va="top", linespacing=1.2)
    fig.text(0.05, 0.045, f"Analysis by {AUTHOR} · Data: nflverse · Python", fontsize=7, color=MUTED)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "7_verdict_card.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Write-up helpers
# ---------------------------------------------------------------------------
def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def one_in(p: float) -> str:
    return f"about 1 in {round(1 / p):,}" if p > 0 else "effectively zero"


def fmt_metric(metric: str, v: float) -> str:
    if metric in ("fg_over_exp", "opp_fg_over_exp"):
        return f"{100 * v:+.1f} pts"
    if metric in ("fumble_recovery_rate", "os_win_pct"):
        return pct(v)
    if metric == "to_margin_pg":
        return f"{v:+.2f}"
    return f"{v:+.3f}"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False))


def html_table(df: pd.DataFrame, num_from: int = 1, label: str = "Table") -> str:
    """A table in its own scroll frame. The frame is focusable and named so keyboard users can scroll it."""
    th = "".join(f"<th{' class=num' if i >= num_from else ''}>{c}</th>" for i, c in enumerate(df.columns))
    rows = "".join("<tr>" + "".join(f"<td{' class=num' if i >= num_from else ''}>{x}</td>"
                                    for i, x in enumerate(r)) + "</tr>" for r in df.itertuples(index=False))
    return (f'<div class="tbl" tabindex="0" role="region" aria-label="{_h.escape(label)}"><table><thead><tr>{th}</tr>'
            f'</thead><tbody>{rows}</tbody></table></div>')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()   # one says "download everything", the other "download nothing"
    mode.add_argument("--refresh", action="store_true", help="re-download all data")
    mode.add_argument("--cached", action="store_true", help="never download; rebuild from the saved data files")
    args = ap.parse_args()
    global CACHED_ONLY
    CACHED_ONLY = args.cached
    OUT.mkdir(exist_ok=True)

    print("Loading nflverse data ...")
    sched, pbp, ftn = load_all(args.refresh)
    check_charting(sched, pbp, ftn)   # before anything is calculated or written
    tg = team_games(sched)
    ts = team_seasons(tg)
    epa = epa_team_seasons(pbp)

    # 0. Check the figures we started from
    den_all = tg[tg.team == TEAM]
    reg = den_all[(den_all.season == SEASON) & (den_all.game_type == "REG")]
    post = den_all[(den_all.season == SEASON) & (den_all.game_type != "REG")]
    live = den_all[(den_all.season == LIVE) & (den_all.game_type == "REG")]
    asked = live[live.week <= ASKED_WEEK]   # the 2026 figures in the original question were as of this week

    def playoff(opp):
        r = post[post.opp == opp].iloc[0]
        return f"{'W' if r.win == 1 else 'L'} {int(r.pf)}-{int(r.pa)}"

    checks = pd.DataFrame([
        ("2025 regular-season record", "14-3", record(reg.win.sum(), len(reg))),
        ("2025 one-score record (8 points or fewer)", "11-2", record(reg[reg.one_score].win.sum(), int(reg.one_score.sum()))),
        ("2025 point differential", "+90", f"{int(reg.margin.sum()):+d}"),
        ("Divisional round vs Buffalo", "W 33-30", playoff("BUF")),
        ("AFC Championship vs New England", "L 7-10", playoff("NE")),
        (f"{LIVE} record through week {ASKED_WEEK}", "4-2", record(asked.win.sum(), len(asked))),
        (f"{LIVE} one-score record through week {ASKED_WEEK}", "4-0",
         record(asked[asked.one_score].win.sum(), int(asked.one_score.sum()))),
    ], columns=["Figure", "Stated", "From the data"])
    checks["Match"] = np.where(checks.Stated == checks["From the data"], "yes", "NO")
    print(checks.to_string(index=False))

    # 1. Expected wins
    m, cur, models = expected_wins(ts, epa)
    fit_reg = tg[(tg.game_type == "REG") & tg.season.isin(FIT)]
    models["epa_os_model"]["games"] = int(fit_reg[fit_reg.one_score].game_id.nunique())
    assert models["epa_os_model"]["team_games"] == 2 * models["epa_os_model"]["games"], "one-score count mismatch"
    os_share = float(fit_reg[fit_reg.home == 1].one_score.mean())   # share of games decided by one score
    den = cur[cur.team == TEAM].iloc[0]
    pyth_check = pyth_exponent_check(ts, den)
    rank_net = int((cur.net_epa > den.net_epa).sum()) + 1
    rank_over = int((cur.wins_over_epa > den.wins_over_epa).sum()) + 1
    p_hat = float(den.exp_os_pct)
    n_os, k_os = int(den.os_games), int(den.os_wins)
    binom = {"coin": binom_tail(k_os, n_os, 0.5), "expected": binom_tail(k_os, n_os, p_hat), "p_hat": p_hat}

    # 2. History
    pairs, big, hs = history(ts)

    # 3. The close games
    games, tl, bk, fourth = close_games(tg, pbp, SEASON)
    po_games = close_games(tg, pbp, SEASON, "POST")[0]
    win_ids = games.result == "W"
    tot = bk.loc[games[win_ids].game].sum()
    q4_total = float(tot["Q4/OT offence"] + tot["Q4/OT defence"])
    lost_total = float(tot["Turnovers"] + tot["Special teams & kicks"])
    games["biggest_help"] = [f"{bk.loc[g].idxmax()} ({bk.loc[g].max():+.1f})" for g in games.game]

    # 4. Skill signals
    fg = fg_expected(pbp)
    sm, sig = skill_signals(pbp, ts, epa, fg)
    sg = sig.set_index("metric")

    # 5. Luck
    print("Training the win-probability stand-in model ...")
    wp_model, wp_stats = train_wp_model(pbp)
    chance, rates = chance_plays(pbp, ftn, fg, wp_model)
    g_luck, luck_by_season, luck, top_luck, all_luck = luck_tables(chance, games, tg)
    games = games.merge(g_luck[["game_id", "luck_total", "luck_adj_win_chance", "decided_by_luck"]], on="game_id")
    # Plays that enter the luck measure under two headings (e.g. a 4th-down pass: conversion and interception)
    dc = team_luck(chance, TEAM)
    dc = dc[(dc.season_type == "REG") & dc.game_id.isin(games.game_id)]
    per_play = dc.groupby(level=0).type.agg(lambda t: " + ".join(sorted(t)))
    multi = per_play[dc.groupby(level=0).size() > 1]
    luck["overlap_close_games"] = {"entries": len(dc), "plays": int(dc.index.nunique()), "overlaps": int(len(multi)),
                                   "pairs": {k: int(v) for k, v in multi.value_counts().items()}}

    # 6. Denver across seasons + live check
    seasons = denver_seasons(m)
    seasons = seasons.merge(season_extras(pbp, luck_by_season, seasons.season.tolist()), on="season", how="left")
    lv = seasons[seasons.season == LIVE].iloc[0]
    live_ts = ts[(ts.team == TEAM) & (ts.season == LIVE)].iloc[0]
    games26, tl26, bk26, _ = close_games(tg, pbp, LIVE)
    g26, _, luck26, _, _ = luck_tables(chance, games26, tg)
    # The pre-registered test: only games from PREREG["from_week"] on, judged against the frozen yardstick
    pr = PREREG
    tw = g26[g26.week >= pr["from_week"]]
    left = int(((sched.season == LIVE) & (sched.game_type == "REG") & sched.home_score.isna()
                & ((sched.home_team == TEAM) | (sched.away_team == TEAM))).sum())
    n_t, k_t = len(tw), int((tw.result == "W").sum())
    p_t = binom_tail(k_t, n_t, pr["p"]) if n_t else None
    luck_t = float(tw.luck_total.sum()) if n_t else 0.0
    status = ("pending" if n_t < pr["min_games"] else
              "against" if p_t < pr["alpha"] and luck_t < pr["luck_max"] else
              "unusual_luck" if p_t < pr["alpha"] else "consistent")
    thresholds = {n: next((k for k in range(n + 1) if binom_tail(k, n, pr["p"]) < pr["alpha"]), None)
                  for n in range(pr["min_games"], 9)}
    # Outcomes that can still happen: at most n_t + left qualifying games, and no more losses than already taken
    reachable = {n: k for n, k in thresholds.items()
                 if k is not None and n_t <= n <= n_t + left and k - k_t <= n - n_t}
    need = max(0, pr["min_games"] - n_t)   # more close games needed before the test can judge at all
    p_enough = (1.0 if need == 0 else 0.0 if need > left else binom_tail(need, left, os_share))
    prereg = {**pr, "n": n_t, "wins": k_t, "p_tail": p_t, "luck": luck_t, "status": status,
              "games_left": left, "known_close": int((g26.week < pr["from_week"]).sum()), "thresholds": thresholds,
              "reachable": reachable, "close_games_needed": need, "league_one_score_share": os_share,
              "p_enough_games": p_enough}
    s3 = seasons[seasons.season >= 2024]
    ps = np.concatenate([[p] * int(n) for p, n in zip(s3.exp_os_pct, s3.os_games)])
    span = {"os_wins": float(s3.os_wins.sum()), "os_games": int(s3.os_games.sum()),
            "exp": float(s3.exp_os_wins.sum()),
            "p_at_least": poisson_binomial_tail(int(s3.os_wins.sum()), ps)}
    live_p = {"p_all_close_wins": float(lv.exp_os_pct ** int(lv.os_games)) if lv.os_wins == lv.os_games
              else binom_tail(int(lv.os_wins), int(lv.os_games), float(lv.exp_os_pct))}
    # Data cut-off: the last league week with every game played (not Denver's last game date)
    wk = sched[(sched.season == LIVE) & (sched.game_type == "REG")].groupby("week")
    done = wk.home_score.apply(lambda s: s.notna().all())
    league_week = int(done[done].index.max())
    last_week = int(live.week.max())   # Denver's latest game (a league week can still be in progress)
    played = sched[(sched.season == LIVE) & sched.home_score.notna()]
    last_game = pd.Timestamp(played.gameday.max())
    dl_log = json.loads((RAW / DOWNLOAD_LOG).read_text()) if (RAW / DOWNLOAD_LOG).exists() else {}
    # When the schedule was downloaded: the logged time if there is one, else the file's save time
    pulled = (pd.Timestamp(dl_log["schedules.parquet"]).tz_localize(None) if "schedules.parquet" in dl_log
              else pd.Timestamp((RAW / "schedules.parquet").stat().st_mtime, unit="s"))
    cutoff = (f"{LIVE} games played up to {last_game:%d %b %Y} (Denver through week {last_week}"
              + (f", league through week {league_week}" if league_week < last_week else "")
              + f"); data pulled {pulled:%d %b %Y}")
    e26 = epa[epa.season == LIVE].set_index("team")
    lb26 = luck_by_season[luck_by_season.season == LIVE].sort_values("luck", ascending=False).reset_index(drop=True)
    luck_types = {"4th-down conversion": "4th-down outcomes", "Interception luck": "interception-worthy throws",
                  "Fumble recovery": "fumble recoveries", "Opponent kick": "opponents' kicks"}
    live_x = {
        "games": len(live), "week": last_week,
        "off_rank": int(e26.off_epa.rank(ascending=False)[TEAM]), "def_rank": int(e26.def_epa.rank()[TEAM]),
        "luck": float(lb26.loc[lb26.team == TEAM, "luck"].iloc[0]),
        "luck_rank": int(lb26.index[lb26.team == TEAM][0]) + 1, "luck_teams": len(lb26),
        "close_by_type": {luck_types[t]: float(g26[t].sum()) for t in luck_types if t in g26},
    }

    # 7. Season retrospective
    print("Retrospective: game log, offence/defence, win ranges, close-game models ...")
    log = game_log(tg, pbp, epa, SEASON)
    prof = off_def_profile(pbp)
    pf_ = prof.set_index(["side", "metric"])
    mm = fit_margin_model(tg, epa)
    wr = win_ranges(den, log, mm, models, m)
    cgm = close_game_models(tg, epa, sm, games)
    loo = model_a_leave_out(tg, pbp, games, cgm)
    late = late_game_benchmark(tg, pbp, bk, games)
    near, ms = matched_teams(ts, epa)
    rb = robustness(tg, ts, epa, den)
    games24, _, bk24, _ = close_games(tg, pbp, 2024)
    g24 = luck_tables(chance, games24, tg)[0]
    y2y = compare_seasons(tg, pbp, sm, luck_by_season, {2024: bk24, SEASON: bk}, {2024: g24, SEASON: g_luck})
    po_full, _, po_bk, _ = close_games(tg, pbp, SEASON, "POST")
    po_luck = luck_tables(chance, po_full, tg)[0].set_index("game_id").luck_total
    s_po = scrimmage(pbp[pbp.game_id.isin(po_full.game_id)])
    po_net = (s_po[s_po.posteam == TEAM].groupby("game_id").epa.mean()
              - s_po[s_po.defteam == TEAM].groupby("game_id").epa.mean())
    erank = epa[epa.season == SEASON].assign(rank=lambda d: d.net_epa.rank(ascending=False).astype(int)).set_index("team")
    po_tab = po_full.assign(net_pp=po_full.game_id.map(po_net), luck=po_full.game_id.map(po_luck),
                            opp_rank=po_full.opp.map(erank["rank"]))
    po_tab["round"] = po_tab.week.map({19: "Wild card", 20: "Divisional", 21: "AFC Championship", 22: "Super Bowl"})
    po_qb = playoff_qb_notes(sched, po_tab, args.refresh)   # reads the injury file, so it runs before the manifest
    reg_q4 = float((bk["Q4/OT offence"] + bk["Q4/OT defence"]).mean())   # per regular-season close game
    s24 = seasons[seasons.season == 2024].iloc[0]
    traj = trajectory_games(tg, pbp, epa, (2024, SEASON, LIVE))
    cb = comeback_baseline(tg, pbp)
    # Deserve-to-win cross-check (an independent method; see section 6b above)
    mplays = {y: load_meter_plays(y, args.refresh) for y in (SEASON, LIVE)}
    if not set(live.game_id) <= set(mplays[LIVE].game_id):   # cache older than the latest game
        if CACHED_ONLY:
            raise SystemExit(f"--cached: data/raw/meter_{LIVE}.parquet is older than the latest game in the "
                             "saved schedule. Nothing was downloaded.")
        mplays[LIVE] = load_meter_plays(LIVE, True)
    dtw = pd.concat([denver_meter(mplays[y], tg, y) for y in (SEASON, LIVE)], ignore_index=True)
    ex = deserve_to_win(mplays[SEASON], METER["example"]["game_id"])
    meter = {"by_season": {y: meter_summary(dtw[dtw.season == y]) for y in (SEASON, LIVE)},
             "example_rebuilt": ex["p_home"], "example_published": METER["example"]["published"]}

    scorecard = [
        ("High", f"Denver were a good team, but {den.wins:.0f} wins overstated their underlying level.",
         f"Points and efficiency both say about {(den.pyth_wins + den.epa_wins) / 2:.0f} wins; {N_SIMS:,} simulated seasons "
         f"put the 10th–90th percentile range at {wr['sim_80'][0]:.0f}–{wr['sim_80'][1]:.0f}, with {den.wins:.0f} or "
         f"more wins in {pct(wr['sim_p_actual'])}. Only {rb['rolling']['n_gap_ge']} of {rb['rolling']['n']} "
         f"team-seasons from 2015 to {SEASON - 1} ({pct(rb['rolling']['share_gap_ge'], 1)}) beat an efficiency "
         "estimate fitted on earlier seasons by as much."),
        ("High", f"An {k_os}-{n_os - k_os} one-score record is not a reliable baseline for future seasons.",
         f"Close-game win % barely repeats (r = {hs['r_os']:.2f}); the {ms['k']} teams most like Denver 2025 won "
         f"{pct(ms['os_pct_next'])} of close games the next year and {ms['fewer_next']} of {ms['k']} won fewer games; "
         f"the same coach and QB went {s24.os_record} in close games in 2024."),
        ("Moderate", "Denver's fourth-quarter success was less repeatable than its overall efficiency.",
         f"Across teams, 4th-quarter defence repeats at r = {sg.loc['q4_def_epa', 'year_to_year_r']:.2f} and QB late & "
         f"close at r = {sg.loc['late_close_dropback_epa', 'year_to_year_r']:.2f}, against "
         f"{sg.loc['net_epa', 'year_to_year_r']:.2f} for efficiency. Adding last season's late-game numbers to a "
         f"close-game model did not improve its predictions in a look-back test "
         f"(log loss {cgm['C']['log_loss']:.5f} with them vs {cgm['B']['log_loss']:.5f} without; lower is better)."),
        ("Moderate", "The underlying quality came mainly from the defence.",
         f"Defence ranked #{pf_.loc[('Defence', 'success'), 'rank_2025']} in success rate allowed and "
         f"#{pf_.loc[('Defence', 'red_zone'), 'rank_2025']} in red-zone TD rate allowed; the offence was "
         f"#{pf_.loc[('Offence', 'epa'), 'rank_2025']} in EPA per play."),
        ("Still uncertain", "How the roughly 3 extra wins split between chance, coaching, quarterback execution and "
         "other situational factors.",
         "Chance plays explain none of them (they went slightly against Denver), but the data can't separate "
         "repeatable late-game skill from a hot streak in one season; the 2026 start "
         f"({lv.os_record} in close games) is too short to settle it."),
    ]

    # ---- Charts
    # The gap between actual and expected wins is stated, not attributed: the data can't split it between
    # execution, coaching, opponents and chance (see the "still uncertain" row of the scorecard).
    verdict = (f"A good team whose record ran ahead of its efficiency: points and efficiency both say about "
               f"{den.epa_wins:.0f} wins, they won {den.wins:.0f}, and history says an {k_os}-{n_os - k_os} "
               "close-game record is hard to repeat.")
    skill = [
        f"Top-{rank_net} efficiency (net EPA per play {den.net_epa:+.3f}): good enough for about "
        f"{den.epa_wins:.0f} wins, and to expect {pct(p_hat)} of close games, not 50%.",
        f"An elite defence: #{pf_.loc[('Defence', 'success'), 'rank_2025']} in success rate allowed, "
        f"#{pf_.loc[('Defence', 'sack_rate'), 'rank_2025']} in sack rate, "
        f"#{pf_.loc[('Defence', 'red_zone'), 'rank_2025']} in red-zone TD rate allowed. The offence was mid-pack "
        f"(#{pf_.loc[('Offence', 'epa'), 'rank_2025']} in EPA per play).",
        f"Not lucky bounces: chance plays cost Denver {abs(luck['den_luck_2025']):.1f} wins over the season "
        f"(#{luck['den_luck_rank_2025']} of 32) and decided {word(luck['n_decided_by_luck']).replace('zero', 'none')} of the {int(win_ids.sum())} close wins.",
        f"Still winning close games in {LIVE}: {lv.os_record} so far, {lv.record} overall (though chance plays helped by "
        f"{luck26['den_luck_close_games']:+.1f} wins this time).",
    ]
    luck_pts = [
        f"{record(den.os_wins, n_os)} in one-score games is "
        f"{den.os_wins_over_exp:.1f} more close wins than a team this efficient would expect; "
        f"no team since {HIST_FIRST} has won more one-score games.",
        f"Chance of {k_os}-{n_os - k_os} or better: {pct(binom['coin'], 1)} if each game were a coin flip, "
        f"{pct(binom['expected'], 1)} at Denver's expected rate.",
        f"Close-game win % barely repeats (r = {hs['r_os']:.2f}). The {hs['n_big']} teams with 9+ close wins "
        f"fell from {pct(hs['big_os_pct'])} to {pct(hs['big_os_pct_next'])} the next year.",
        f"Same coach and QB went {s24.os_record} in close games in 2024 at similar efficiency "
        f"({s24.net_epa:+.3f} vs {den.net_epa:+.3f}).",
        f"Even the late-game edges barely repeat: 4th-quarter defence r = {sg.loc['q4_def_epa', 'year_to_year_r']:.2f}, "
        f"QB late & close r = {sg.loc['late_close_dropback_epa', 'year_to_year_r']:.2f}.",
    ]
    print("Drawing charts ...")
    for layout in LAYOUTS.values():
        L.update(layout)
        chart_expected(den)
        chart_timelines(games, tl)
        chart_history(pairs, big, hs, ts[(ts.team == TEAM) & (ts.season == SEASON)].iloc[0], live_ts)
        chart_decided(games, bk, q4_total, lost_total)
        chart_late(games, bk)
        chart_luck(g_luck)
        chart_repeat(sig)
        chart_verdict(verdict, skill, luck_pts)
        chart_game_log(log)
        chart_win_range(wr)
        chart_two_seasons(tg)
        chart_trajectory(traj, seasons)
    L.update(LAYOUTS["desktop"])
    chart_card(verdict, [
        (record(den.wins, int(den.games)), "2025 regular-season record"),
        (f"{k_os}-{n_os - k_os}", "in one-score games (8 points or fewer)"),
        (f"{den.epa_wins:.1f}", "wins expected from efficiency"),
    ])

    # ---- Tables and findings
    games_out = games.assign(
        lowest_win_chance=lambda d: (100 * d.min_wp).round(0).astype(int).astype(str) + "%",
        chance_play_luck_pts=lambda d: (100 * d.luck_total).round(0).astype(int),
        luck_adj_win_chance_pct=lambda d: (100 * d.luck_adj_win_chance).round(0).astype(int))
    games_out.drop(columns=["timeline"], errors="ignore").to_csv(OUT / "close_games_2025.csv", index=False)
    po_games.to_csv(OUT / "close_games_2025_playoffs.csv", index=False)
    bk.round(2).to_csv(OUT / "close_games_epa_split_2025.csv")
    fourth.to_csv(OUT / "fourth_downs_close_games_2025.csv", index=False)
    big.to_csv(OUT / "history_9plus_one_score_wins.csv", index=False)
    cur.round(3).to_csv(OUT / "expected_wins_2025_all_teams.csv", index=False)
    sig.round(4).to_csv(OUT / "skill_vs_luck_signals.csv", index=False)
    seasons.round(3).to_csv(OUT / "denver_by_season.csv", index=False)
    luck_by_season.round(3).to_csv(OUT / "chance_play_luck_by_team_season.csv", index=False)
    top_luck.drop(columns=["team"]).round(3).to_csv(OUT / "biggest_chance_plays_close_games_2025.csv", index=False)
    g26.to_csv(OUT / f"close_games_{LIVE}.csv", index=False)
    checks.to_csv(OUT / "figure_checks.csv", index=False)
    log.round(3).to_csv(OUT / "game_log_2025.csv", index=False)
    traj.round(3).to_csv(OUT / "denver_games_2024_onward.csv", index=False)
    dtw.round(3).to_csv(OUT / "deserve_to_win_denver.csv", index=False)
    prof.round(4).to_csv(OUT / "offence_defence_profile.csv", index=False)
    near.round(3).to_csv(OUT / "matched_teams.csv", index=False)
    y2y.to_csv(OUT / "denver_2024_vs_2025.csv", index=False)
    po_tab.drop(columns=["top_play"]).round(3).to_csv(OUT / "playoffs_2025.csv", index=False)
    pd.DataFrame(rb["thresholds"]).round(4).to_csv(OUT / "robustness_close_game_definitions.csv", index=False)

    F = {
        "cutoff": cutoff, "updated": f"updated {pulled.day} {pulled:%b %Y} (Denver through week {last_week})",
        "last_week": last_week, "last_game": f"{last_game:%Y-%m-%d}",
        "data_pulled": f"{pulled:%Y-%m-%d}", "verdict": verdict,
        "checks": checks.to_dict("records"),
        "denver_2025": {k: (float(v) if isinstance(v, (int, float, np.number)) else v)
                        for k, v in den.items()},
        "net_epa_rank": rank_net, "wins_over_epa_rank": rank_over, "models": models, "pyth_check": pyth_check,
        "binomial": binom, "history": {k: v for k, v in hs.items()},
        "q4_total_epa_close_wins": q4_total, "to_st_total_epa_close_wins": lost_total,
        "signals": sig.to_dict("records"), "wp_model": wp_stats, "chance_rates": rates,
        "luck": luck, "luck_2026_close_games": luck26, "span_2024_2026": span, "live": live_p,
        "denver_by_season": seasons.to_dict("records"),
        "win_ranges": {k: v for k, v in wr.items() if k != "game_p"}, "margin_model": mm,
        "close_game_models": cgm, "matched_teams": ms, "robustness": rb,
        "scorecard": [{"confidence": a, "finding": b, "evidence": c} for a, b, c in scorecard],
    }
    F["live_detail"] = live_x
    F["prereg"] = prereg
    F["comeback_baseline"] = cb
    F["deserve_to_win"] = meter
    F["scale"] = {"games": int(sched.home_score.notna().sum()), "plays": int(pbp.posteam.notna().sum())}
    F["late_game_benchmark"] = late
    F["model_a_leave_out"] = loo
    # The exact inputs behind this release, saved next to the outputs. Every input is loaded by this point
    # (schedules, play-by-play, FTN charting, the deserve-to-win plays and the injury report).
    man = data_manifest()
    man_dir = OUT / "manifests"
    man_dir.mkdir(exist_ok=True)
    man_path = man_dir / f"data_{pulled:%Y-%m-%d}_week{last_week:02d}.json"
    man_path.write_text(json.dumps(man, indent=1))
    F["data_manifest"] = {"file": f"outputs/manifests/{man_path.name}", "files": len(man["files"]),
                          "rows": int(sum(f["rows"] for f in man["files"]))}
    R = {"live": live_x, "log": log, "traj": traj, "cb": cb, "dtw": dtw, "meter": meter, "prof": prof, "wr": wr, "mm": mm, "cgm": cgm, "near": near, "ms": ms, "rb": rb, "y2y": y2y,
         "po": po_tab, "po_bk": po_bk, "reg_q4": reg_q4, "scorecard": scorecard, "prereg": prereg, "late": late, "loo": loo,
         "po_qb": po_qb}
    (OUT / "findings.json").write_text(json.dumps(F, indent=2, default=float))

    S = build_sections(F, den, games_out, sig, seasons, hs, binom, luck, luck26, span, live_p, lv, verdict,
                       skill, luck_pts, po_games, q4_total, lost_total, big, wp_stats, rates, fourth, bk, top_luck, g26,
                       R)
    method = method_md(wp_stats, pyth_check, float(den.pyth_wins), luck["overlap_close_games"],
                       F["data_manifest"]["file"])
    write_readme(S, F, method)
    write_page(S, F, den, binom, method)
    print(f"Done. Figures in {FIG}, tables in {OUT}, page in {SITE}")


# ---------------------------------------------------------------------------
# Write-up: one set of sections, rendered to the README and to the web page
# ---------------------------------------------------------------------------
import re           # noqa: E402
import html as _h   # noqa: E402

REPO_URL = "https://github.com/INSUL4RITY/sports-analytics"
ORIGINALS_URL = f"{REPO_URL}/blob/{DATA_UPDATE['commit']}/broncos-luck-or-skill/README.md"
PAGE_URL = "https://insul4rity.github.io/sports-analytics/broncos-luck-or-skill/"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def word(n: int) -> str:
    return ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen"][n] if 0 <= n <= 13 else str(n)


def build_sections(F, den, games, sig, seasons, hs, binom, luck, luck26, span, live_p, lv, verdict,
                   skill, luck_pts, po_games, q4_total, lost_total, big, wp_stats, rates, fourth, bk, top_luck, g26,
                   R):
    S = []
    mo = F["models"]
    pc = F["pyth_check"]
    n_os, k_os = int(den.os_games), int(den.os_wins)
    wins = games[games.result == "W"]
    sg = sig.set_index("metric")
    N = {k: i for i, k in enumerate(SECTION_ORDER)}
    pf_ = R["prof"].set_index(["side", "metric"])
    wr, ms = R["wr"], R["ms"]

    S.append(dict(id="verdict", title="The short answer", paras=[
        f"**{verdict}**",
        f"**Repeatable quality:** an elite defence (#{pf_.loc[('Defence', 'success'), 'rank_2025']} in success rate "
        f"allowed, #{pf_.loc[('Defence', 'sack_rate'), 'rank_2025']} in sack rate) and a mid-pack offence "
        f"(#{pf_.loc[('Offence', 'epa'), 'rank_2025']} in EPA per play) made Denver "
        f"{ordinal(F['net_epa_rank'])} of 32 in efficiency: roughly an {den.epa_wins:.0f}-win team, with a plausible "
        f"range of {wr['sim_80'][0]:.0f}–{wr['sim_80'][1]:.0f}. "
        f"**Close games:** {k_os}-{n_os - k_os} in one-score games, {den.os_wins_over_exp:.1f} wins more than a "
        f"team this efficient would expect. Denver played well late in {R['late']['den_positive']} of the "
        f"{R['late']['den_n']} close wins" + (" and the bounces didn't favour them" if luck["den_luck_2025"] < 0 else "")
        + ", but the data can't split that gap "
        "between execution, coaching, opponents and chance. "
        f"**Heading into {LIVE}:** the {ms['k']} most similar teams since 2010 averaged {ms['wins17_next']:.1f} wins "
        f"the following year, and {ms['fewer_next']} of {ms['k']} won fewer games.",
        "**What “luck” means here:** results that don't repeat from one season to the next. It doesn't "
        "mean the players did nothing right; winning a fourth quarter takes real plays. Section "
        f"{N['luck']} measures the narrowest kind of luck, chance plays such as fumble recoveries and missed "
        "kicks, and those actually went against Denver.",
    ]))

    chk = pd.DataFrame(F["checks"])
    S.append(dict(id="checks", title="0. Checking the starting figures", paras=[
        "Before any analysis, every figure in the question was recomputed from nflverse schedules. "
        "A one-score game is one decided by 8 points or fewer (regular season; playoffs reported separately; "
        "a tie would count as half a win)."
        + (" All figures match." if (chk.Match == "yes").all() else " **Some figures differ: the data's values are used.**"),
        f"**About the playoffs:** including them, Denver were "
        f"{record(k_os + (po_games.result == 'W').sum(), n_os + len(po_games))} in one-score games "
        f"({'; '.join(f'{r.result} {r.den_pts}-{r.opp_pts} vs {r.opp}' for r in po_games.itertuples())}). The "
        f"headline stays {k_os}-{n_os - k_os} because every historical comparison here uses regular-season "
        f"records, so the definition has to match. Both playoff games, including the loss, are covered in section "
        f"{N['playoffs']}.",
    ], table=chk))

    S.append(dict(id="expected", title=f"1. Denver won about {den.wins - den.epa_wins:.0f} more games than expected", paras=[
        f"There are two standard ways to estimate how many games a team should have won. **From points**, "
        f"using the Pythagorean formula (points scored^2.37 ÷ (scored^2.37 + allowed^2.37)): a team that scores "
        f"{den.pf:.0f} and allows {den.pa:.0f} usually wins **{den.pyth_wins:.1f}** of 17. "
        f"**From efficiency**: a straight-line fit of win % on net EPA per play (offence minus defence) across "
        f"{mo['epa_win_model']['n']} team-seasons from 2010 to 2024 (R² = {mo['epa_win_model']['r2']:.2f}) "
        f"gives **{den.epa_wins:.1f}**.",
        f"Denver won {den.wins:.0f}, which is **{den.wins - den.pyth_wins:+.1f}** above the points estimate and "
        f"**{den.wins - den.epa_wins:+.1f}** above the efficiency estimate. That was the "
        f"{'' if F['wins_over_epa_rank'] == 1 else ordinal(F['wins_over_epa_rank']) + '-'}largest gap in the league in 2025. Their efficiency ranked "
        f"{ordinal(F['net_epa_rank'])}, so the team was good; the record just ran ahead of how they played.",
        f"**Checking the {PYTH_EXP}.** {PYTH_EXP} is the standard NFL exponent (from Daryl Morey's original work), "
        f"not one fitted here. Testing every exponent from 1.5 to 3.5 on the same {pc['n']} team-seasons, the best "
        f"fit is **{pc['best']:.2f}** (typical error {pc['rmse_best']:.2f} wins per season, vs {pc['rmse_std']:.2f} "
        f"for {PYTH_EXP}). With {pc['best']:.2f}, Denver's expected wins rise to {pc['den_best']:.1f}, so they still "
        f"won about {den.wins - pc['den_best']:.0f} more than their points predicted. Any exponent from 2 to 3 gives "
        f"{pc['den_2']:.1f}–{pc['den_3']:.1f} expected wins, so the finding doesn't depend on this choice.",
        f"**Close games.** Fitting one-score win % on net EPA per play (same team-seasons; "
        f"{mo['epa_os_model']['games']:,} one-score games, which is {mo['epa_os_model']['team_games']:,} team "
        f"appearances because each game counts once for each team; weighted by games played) shows that a team as "
        f"efficient as Denver typically wins **{pct(binom['p_hat'])}** of close games. That is better than 50%, "
        f"but efficiency explains only a small part of close results (R² = {mo['epa_os_model']['r2']:.2f}). "
        f"That means {binom['p_hat'] * n_os:.1f} expected close wins out of {n_os}. Denver won {k_os}: "
        f"**{den.os_wins_over_exp:+.1f} above expectation**.",
        "*How to read the chart:* each row is one estimate. The gray dot is what was expected, the orange dot "
        "is what happened, and the gap between them is what efficiency can't explain.",
    ], img=("1_expected_vs_actual.png", "Dumbbell chart of expected versus actual wins")))

    prev11 = [r for r in hs["list_11plus"] if not (r["team"] == TEAM and r["season"] == SEASON)]
    nxt = []
    for r in prev11:
        b = big[(big.team == r["team"]) & (big.season == r["season"])].iloc[0]
        nxt.append(f"{r['team']} {r['season']} ({int(b.os_wins)}-{int(b.os_games - b.os_wins)} in close games) "
                   f"went {int(b.os_wins_next)}-{int(b.os_games_next - b.os_wins_next)} in close games and "
                   f"{record(b.wins_next, int(b.games_next))} overall the next year")
    S.append(dict(id="binomial", title=f"2. How unlikely is {k_os}-{n_os - k_os}?", paras=[
        f"If every one-score game were a 50/50 coin flip, the chance of winning {k_os} or more of {n_os} is "
        f"**{pct(binom['coin'], 1)}** ({one_in(binom['coin'])}). At Denver's efficiency-based rate of "
        f"{pct(binom['p_hat'])} per game, it is **{pct(binom['expected'], 1)}** ({one_in(binom['expected'])}).",
        f"That is rare for any one team, but with 32 teams every season, someone usually ends up with an unusual "
        f"close-game record. Since {HIST_FIRST}, {hs['n_11plus']} of {hs['n_team_seasons']} team-seasons won 11 or more "
        f"one-score games. Denver 2025 is one of them, and nobody won more. The others: " + "; ".join(nxt) + ".",
        "In plain words: even for a good team, 11-2 in close games is unusual. That is the first sign that "
        "something other than skill was involved.",
    ]))

    bt = big.assign(
        Team=big.team, Season=big.season,
        **{"Close games": [record(w, int(g)) for w, g in zip(big.os_wins, big.os_games)],
           "Record": [record(w, int(g)) for w, g in zip(big.wins, big.games)],
           "Next yr close": [record(w, int(g)) for w, g in zip(big.os_wins_next, big.os_games_next)],
           "Next yr record": [record(w, int(g)) for w, g in zip(big.wins_next, big.games_next)]},
    )[["Team", "Season", "Close games", "Record", "Next yr close", "Next yr record"]]
    S.append(dict(id="history", title="3. Close-game records don't repeat", paras=[
        f"{hs['n_big']} teams since {HIST_FIRST} won 9 or more one-score games in a season. Together they won "
        f"{pct(hs['big_os_pct'])} of their close games. The next season the same teams won "
        f"**{pct(hs['big_os_pct_next'])}**, slightly worse than a coin flip. Their wins fell from "
        f"{hs['big_wins']:.1f} to {hs['big_wins_next']:.1f} per 17 games, and {hs['big_fewer_wins_next']} of "
        f"{hs['n_big']} won fewer games.",
        f"Across all {hs['n_pairs_os']} pairs of consecutive team-seasons, one season's one-score win % predicts the next "
        f"with a correlation of just **r = {hs['r_os']:.2f}** (0 means no relationship, 1 means it repeats exactly). "
        f"Overall win % carries over much more (r = {hs['r_win']:.2f}).",
        "*How to read the chart:* each gray dot is one team-season. If close-game records repeated, the dots "
        "would rise from bottom-left to top-right. Instead they form a flat cloud around 50%. Denver's 2026 "
        "point (orange) is based on only a few games so far.",
    ], img=("3_history_close_wins_next_season.png", "Scatter of one-score win % this season vs next season"),
        table=bt))

    below = wins[wins.min_wp < 0.25]
    below10 = wins[wins.min_wp < 0.10]
    orank = games.game_id.map(R["log"].set_index("game_id").opp_rank)
    gt = games.assign(**{
        "Game": games.game, "Result": [f"{r} {a}-{b}" for r, a, b in zip(games.result, games.den_pts, games.opp_pts)],
        "Opp. rank": orank.map(lambda r: f"#{int(r)}"),
        "Low win %": games.lowest_win_chance,
        "Q4 deficit": games.q4_max_deficit.map(lambda x: str(x) if x else "–"),
        "TO margin": games.to_margin.map(lambda x: f"{x:+d}" if x else "0"),
        "Q4 off EPA": games.q4_off_epa.map(lambda x: f"{x:+.1f}"),
        "Q4 def EPA": games.q4_def_epa.map(lambda x: f"{x:+.1f}"),
        "Luck (WP pts)": games.chance_play_luck_pts.map(lambda x: f"{x:+d}"),
    })[["Game", "Result", "Opp. rank", "Low win %", "Q4 deficit", "TO margin", "Q4 off EPA", "Q4 def EPA",
        "Luck (WP pts)"]]
    cbk = R["cb"]
    back = wins[wins.q4_max_deficit > 0]
    share_back, base = len(back) / len(wins), cbk["share_trailed_q4"]
    top_half = orank <= 16
    top_g, bot_g = games[top_half], games[~top_half]
    comeback_para = (
        f"**Comebacks and opponents.** Denver trailed at some point in the fourth quarter or overtime in "
        f"**{len(back)} of the {len(wins)} close wins**"
        + (f" (by up to {back.q4_max_deficit.max()} points)" if len(back) else "")
        + f". Across the league ({cbk['seasons']}, {cbk['n_wins']:,} one-score wins), the winner trailed in the "
        f"fourth quarter {pct(base)} of the time, "
        + ("so Denver leaned on late comebacks more than a typical close-game winner. " if share_back > base + 0.1 else
           "so Denver protected leads more often than a typical close-game winner. " if share_back < base - 0.1 else
           "so that part is about normal. ")
        + f"By opponent: {record((top_g.result == 'W').sum(), len(top_g))} in close games against teams in the top "
        f"half of the league by 2025 efficiency, {record((bot_g.result == 'W').sum(), len(bot_g))} against the "
        "bottom half. In the table, *Opp. rank* is the opponent's 2025 efficiency rank (of 32) and *Q4 deficit* "
        "is the most Denver trailed by in the fourth quarter or overtime (– = never behind).")
    S.append(dict(id="games", title=f"4. The {len(wins)} close wins, one by one", paras=[
        "Win probability is nflverse's play-by-play estimate of each team's chance of winning, based on the "
        f"score, time left, field position, down and distance. In **{len(below)} of the {len(wins)} close wins** "
        f"Denver's chance fell below 25% at some point, and in {len(below10)} it fell below 10% "
        f"({', '.join(f'{g} at {pct(w)}' for g, w in zip(below10.game, below10.min_wp))}).",
        comeback_para,
        "*How to read the chart:* the line is Denver's chance of winning from kick-off to the final whistle. "
        "A line that dips far below the gray 50% mark and still finishes at 100% is a comeback.",
        f"The two playoff games are covered separately in section {SECTION_ORDER.index('playoffs')}.",
    ], img=("2_win_probability_close_wins.png", "Small multiples of Denver's win probability in each close win"),
        table=gt))

    btot = bk.loc[wins.game].sum()
    lt = R["late"]
    go = fourth
    S.append(dict(id="decided", title="5. What decided the close games: fourth quarters, not takeaways", paras=[
        "EPA (expected points added) measures how much each play changed the number of points a team can "
        "expect to score. Each play goes into exactly one of five buckets: turnovers first, then special teams "
        "and kicks, then fourth-quarter/overtime offence and defence, then everything else. So the five parts "
        "add up to Denver's net EPA for the game.",
        f"Across the {len(wins)} close wins: Q4/OT defence **{btot['Q4/OT defence']:+.1f}**, Q4/OT offence "
        f"**{btot['Q4/OT offence']:+.1f}**, Q1–Q3 plays {btot['Q1–Q3 plays']:+.1f}, turnovers "
        f"{btot['Turnovers']:+.1f}, special teams and kicks {btot['Special teams & kicks']:+.1f}. Denver didn't win "
        "these games with takeaways or kicking. They won them late: the defence got stops and the offence "
        "made plays when it counted.",
        f"4th downs: across all 13 one-score games Denver went for it {len(go)} times and converted "
        f"{int(go.converted.sum())}. Together those attempts changed Denver's win probability by "
        f"{go.den_wpa_pts.sum():+.0f} points (about {abs(go.den_wpa_pts.sum()) / 100:.1f} wins)"
        + (", so going for it was a modest plus." if go.den_wpa_pts.sum() > 20 else
           (", so it cost them." if go.den_wpa_pts.sum() < -20 else ", so it was not a big factor either way.")),
        "*How to read the chart:* each row is one game. Coloured pieces to the right of zero helped Denver and "
        "pieces to the left hurt them. The white dot is the net.",
        f"**Game by game, late play helped in {lt['den_positive']} of the {lt['den_n']} close wins and hurt in the "
        f"other {lt['den_n'] - lt['den_positive']}** (second chart: the two Q4/OT buckets added together). The total "
        f"is {lt['den_total']:+.1f} EPA, and two games ({' and '.join(lt['top2'])}) supply {pct(lt['top2_share'])} of "
        f"it. The clearest exception is {lt['lowest']['game']}: Denver won with {lt['lowest']['late']:+.1f} late EPA, "
        f"and {lt['lowest']['other_bucket'].lower().replace('&', 'and')} added {lt['lowest']['other_value']:+.1f}.",
        f"**How unusual is that?** By the same rules for every team, the winning side in the {lt['n_wins']:,} "
        f"one-score wins from {FIT.start} to {FIT.stop - 1} averaged {lt['league_mean']:+.1f} late EPA per game "
        f"(winners are often protecting a lead, and only {pct(lt['league_share_positive'])} of them were positive). "
        f"Denver averaged **{lt['den_mean']:+.1f}** across their {lt['den_n']}, "
        + (f"more than every one of the {lt['n_big']} teams in that period with 9 or more close wins (the best was "
           f"{lt['big_best']['team']} {lt['big_best']['season']} at {lt['big_best']['mean']:+.1f}). "
           if lt["big_above_den"] == 0 else
           f"which {lt['big_above_den']} of the {lt['n_big']} teams in that period with 9 or more close wins matched. ")
        + "These are games Denver won, so this shows how well they played late in them. It can't show that the "
        "edge is lasting.",
    ], img=("4_what_decided_each_close_game.png", "Stacked bar chart of EPA by phase for each close game"),
        img2=("12_late_epa_close_wins.png", "Bar chart of Denver's fourth-quarter and overtime EPA in each close win")))

    by_type = luck["den_luck_by_type_2025"]
    sim = luck["simulation"]
    kick = top_luck[top_luck.type == "Opponent kick"]
    example = ""
    if len(kick):
        k = kick.iloc[0]
        example = (f"Example: in week {int(k.week)}, an opponent's field goal (\"{str(k.desc).split(', Center')[0]}\") was a make "
                   f"{pct(1 - k.q)} of the time at that distance. It {'missed' if k.good else 'went in'}. The swing "
                   f"between a make and a miss was {100 * k.swing:.0f} points of win probability, so Denver's luck on "
                   f"that one play was {100 * k.luck:+.0f} points.")
    S.append(dict(id="luck", title="6. High-leverage luck: did the bounces go Denver's way? No.", paras=[
        "Some plays are mostly chance. This measure covers four kinds: **fumble recoveries** (who falls on the "
        "ball), **opponents' field goals and extra points** (compared with the league make rate at that distance), "
        "**interception-worthy throws** (FTN charting flags throws that should have been picked off; which of "
        "them actually are is largely chance), and **4th-down tries** (compared with the league conversion rate "
        "at that distance).",
        "For each play: **luck = actual change in win probability − expected change**. The expected change "
        "weights the good and bad outcomes by how often each normally happens. 100 points of win probability "
        "is about one win. " + example,
        f"**Season total: {luck['den_luck_2025']:+.2f} wins** from chance plays, "
        f"{ordinal(luck['den_luck_rank_2025'])} of 32 (the spread between teams is about "
        f"±{luck['league_luck_sd_2025']:.2f} wins). By type: fumbles {by_type.get('Fumble recovery', 0):+.2f}, "
        f"opponents' kicks {by_type.get('Opponent kick', 0):+.2f}, interception-worthy throws "
        f"{by_type.get('Interception luck', 0):+.2f}, 4th downs {by_type.get('4th-down conversion', 0):+.2f}. "
        f"In the 13 close games combined: {100 * luck['den_luck_close_games']:+.0f} points. "
        f"**{word(luck['n_decided_by_luck']).replace('zero', 'none').capitalize()} of the {len(wins)} close wins** would flip to a likely "
        "loss if the chance plays had gone at normal rates.",
        f"This kind of luck does not repeat. Across all teams, one season's chance-play luck predicts the next with "
        f"r = {luck['luck_year_to_year_r']:.2f} (2022–2025, n = {luck['luck_pairs']} pairs).",
        f"**One caveat: overtime.** The stand-in model behind this measure is least reliable in overtime once a team "
        f"has scored (see the method notes), and {luck['n_ot_untied_den_2025']} of Denver's chance plays in {SEASON} fall there, all in "
        f"the week 13 game at Washington. Leaving them out moves the season total from {luck['den_luck_2025']:+.2f} "
        f"to **{luck['den_luck_2025_excl_ot']:+.2f} wins** ({ordinal(luck['den_luck_rank_2025_excl_ot'])} of 32). "
        + ("Either way the bounces went against Denver, so the conclusion is the same."
           if luck['den_luck_2025_excl_ot'] < 0 else "That changes the sign, so this result is fragile."),
        f"**Sensitivity check.** Replaying the 13 close games {N_SIMS:,} times with every chance play redrawn at its "
        f"normal rate, and everything else kept the same, gives an average of **{sim['expected_wins']:.1f} close "
        f"wins** (10th–90th percentile of replays: {sim['p10']:.0f} to {sim['p90']:.0f}). {k_os} or more happens in "
        f"{pct(sim['p_11_or_more'])} of replays. This starts from the results that actually happened and only "
        f"redraws the chance plays, so the {pct(sim['p_11_or_more'])} shows how sensitive the record is to bounces. "
        f"It is not Denver's chance of going {k_os}-{n_os - k_os}. The average is a little below {k_os} even though chance plays went "
        "slightly against Denver. That's because a game can't be more than won: when replayed bounces go "
        "Denver's way in a game they already won, nothing changes, but when they go the other way a win can "
        "turn into a loss.",
        "*How to read the chart:* each bar is the win probability Denver gained (orange) or lost (blue) from "
        "chance plays in that game. A win would only count as \"decided by luck\" if its bar passed the "
        "+50 line.",
    ], img=("5_luck_per_close_game.png", "Bar chart of chance-play luck per close game")))

    stab = sig.assign(**{
        "Stat": sig.label, "Denver 2025": [fmt_metric(m_, v) for m_, v in zip(sig.metric, sig.den_2025)],
        "League avg": [fmt_metric(m_, v) for m_, v in zip(sig.metric, sig.league_avg_2025)],
        "DEN rank": sig.den_rank_2025.map(lambda r: f"#{r}"),
        "Year-to-year r": sig.year_to_year_r.map(lambda r: f"{r:.2f}"), "Repeats?": sig.repeats,
    })[["Stat", "Denver 2025", "League avg", "DEN rank", "Year-to-year r", "Repeats?"]]
    S.append(dict(id="signals", title="7. Skill signals vs luck signals", paras=[
        "A stat only counts as a skill signal if it carries over from one season to the next. For every stat "
        f"below, the year-to-year correlation is measured across all teams from {FIT.start} to {FIT.stop - 1} "
        "(r ≥ 0.30 = repeats; 0.15–0.30 = weakly; below 0.15 = barely or not). Ranks are out of 32, where "
        "1 is best for Denver.",
        f"Denver's 2025 strengths were concentrated late in games: 4th-quarter defence ranked "
        f"#{sg.loc['q4_def_epa', 'den_rank_2025']}. But late-game stats barely repeat for any team "
        f"(r = {sg.loc['q4_def_epa', 'year_to_year_r']:.2f} for Q4 defence, "
        f"{sg.loc['late_close_dropback_epa', 'year_to_year_r']:.2f} for QB play late in close games). Overall "
        f"efficiency is the one that holds up (r = {sg.loc['net_epa', 'year_to_year_r']:.2f}).",
        f"The classic luck stats did **not** favour Denver. They recovered only "
        f"{fmt_metric('fumble_recovery_rate', sg.loc['fumble_recovery_rate', 'den_2025'])} of fumbles "
        f"(#{sg.loc['fumble_recovery_rate', 'den_rank_2025']}), and opponents made "
        f"{100 * sg.loc['opp_fg_over_exp', 'den_2025']:.1f} more field goals per 100 "
        f"attempts than expected against them. Denver's own kicking was about average "
        f"({100 * sg.loc['fg_over_exp', 'den_2025']:+.1f} makes per 100 attempts vs expected).",
    ], img=("6_what_repeats.png", "Bar chart of year-to-year correlation for each stat"), table=stab))

    s_show = seasons[seasons.season >= 2024]   # the seasons with the same coach and quarterback
    se = s_show.assign(**{
        "Season": s_show.season.astype(str) + np.where(s_show.season == LIVE, f" (thru wk {F['last_week']})", ""),
        "Record": s_show.record, "One-score": s_show.os_record,
        "Expected one-score wins": [f"{e:.1f} of {int(g)}" for e, g in zip(s_show.exp_os_wins, s_show.os_games)],
        "Net EPA/play (rank)": [f"{v:+.3f} (#{r})" for v, r in zip(s_show.net_epa, s_show.net_epa_rank)],
        "Q4/OT net EPA/play (rank)": [f"{v:+.3f} (#{int(r)})" for v, r in zip(s_show.q4_net, s_show.q4_rank)],
        "Chance-play luck, wins (rank)": [f"{v:+.2f} (#{int(r)})" if pd.notna(v) else "–"
                                          for v, r in zip(s_show.luck, s_show.luck_rank)],
    })[["Season", "Record", "One-score", "Expected one-score wins", "Net EPA/play (rank)",
        "Q4/OT net EPA/play (rank)", "Chance-play luck, wins (rank)"]]
    s24 = seasons[seasons.season == 2024].iloc[0]
    tr = seasons[seasons.season >= 2024].set_index("season")
    traj = R["traj"]
    last5 = traj[traj.season == LIVE].den_net_epa.tail(5).mean()
    eff_ranks = [int(tr.loc[y, "net_epa_rank"]) for y in tr.index]
    trajectory_para = (
        f"**Same coach and quarterback in all three seasons.** The close-game record went "
        f"{' → '.join(tr.os_record)}. Over the same seasons, overall efficiency ranked "
        f"{', '.join(f'#{r}' for r in eff_ranks)}, fourth-quarter efficiency ranked "
        f"{', '.join(f'#{int(r)}' for r in tr.q4_rank)}, and chance-play luck ranked "
        f"{', '.join(f'#{int(r)}' for r in tr.luck_rank)}"
        + (", so the record has moved far more than the team underneath it." if max(eff_ranks) - min(eff_ranks) <= 10
           else ".")
        + f" Denver's last five games average {last5:+.3f} net EPA per play, against {lv.net_epa:+.3f} for the "
        f"{LIVE} season so far.")
    tw26 = g26[g26.result == "W"]
    o26 = g26.game_id.map(traj.set_index("game_id").opp_rank)
    k26, base = int((tw26.q4_max_deficit > 0).sum()), R["cb"]["share_trailed_q4"]
    s26 = k26 / max(len(tw26), 1)
    comeback26 = (
        f"In the {len(tw26)} close wins of {LIVE}, Denver trailed in the fourth quarter in {k26} "
        f"(a typical close-game winner: {pct(base)}"
        + ("; so far these wins have been late comebacks more often than usual" if s26 > base + 0.1 else
           "; fewer late comebacks than usual" if s26 < base - 0.1 else "") + "), and "
        f"{int((o26[g26.result == 'W'] <= 16).sum())} of them came against teams in the top half of the league by "
        f"{LIVE} efficiency so far.")
    lx = R["live"]
    pf25 = R["prof"].set_index(["side", "metric"])
    off25, def25 = int(pf25.loc[("Offence", "epa"), "rank_2025"]), int(pf25.loc[("Defence", "epa"), "rank_2025"])
    S.append(dict(id="live", title=f"{LIVE} check: testing the finding on new data", paras=[
        f"Everything else on this page is about {SEASON} and changes only through dated corrections. This section tests the main finding "
        f"(close-game records don't carry over) on {LIVE}, a season the analysis had never seen. If {SEASON}'s "
        f"close-game record were the team's true level, Denver should keep winning most close games. If it was "
        "mostly results that don't repeat, their record should drift back toward what their efficiency predicts.",
        f"**In plain terms:** the {R['ms']['k']} teams most like Denver {SEASON} won {pct(R['ms']['os_pct_next'])} of "
        "their close games the following year, roughly a coin flip. That is an average across teams, not a promise "
        "for any one of them, and half a season is a small sample: a handful of close games can go one way by "
        "chance far more often than it feels like they should.",
        f"**{LIVE} so far ({lx['games']} games, through week {lx['week']}):** {lv.record} overall and "
        f"**{lv.os_record} in one-score games**. But the team underneath has changed. Net efficiency "
        f"{'has dropped to' if lv.net_epa < den.net_epa else 'is'} {lv.net_epa:+.3f} (#{lv.net_epa_rank} of 32, against "
        f"#{F['net_epa_rank']} in 2025), with the offence #{lx['off_rank']} in EPA per play (#{off25} in 2025) and the "
        f"defence #{lx['def_rank']} (#{def25} in 2025). Their record is {lv.wins - lv.pyth_wins:+.1f} wins ahead of "
        f"their points scored and allowed. A team this efficient would expect to win about {pct(lv.exp_os_pct)} of "
        f"close games, so " + (f"winning all {int(lv.os_games)}" if lv.os_wins == lv.os_games else
                               f"winning {int(lv.os_wins)} or more of {int(lv.os_games)}")
        + f" has a {pct(live_p['p_all_close_wins'], 1)} chance.",
        f"**And this time the bounces are going {'Denver' + chr(39) + 's way' if luck26['den_luck_close_games'] > 0 else 'against Denver'}.** "
        f"Chance plays in the close games added **{100 * luck26['den_luck_close_games']:+.0f} points of win "
        f"probability** (about {abs(luck26['den_luck_close_games']):.1f} wins), positive in "
        f"{int((g26.luck_total > 0).sum())} of {len(g26)} games: "
        + ", ".join(f"{k} {v:+.2f} wins" for k, v in sorted(lx["close_by_type"].items(), key=lambda kv: -kv[1]))
        + f". Over the whole season Denver's chance-play luck is {lx['luck']:+.2f} wins, #{lx['luck_rank']} of "
        f"{lx['luck_teams']}; in 2025 it was {luck['den_luck_2025']:+.2f} (#{luck['den_luck_rank_2025']}). Replaying "
        f"the close games with chance plays at normal rates gives about "
        f"{luck26['simulation']['expected_wins']:.1f} wins out of {len(g26)}. " + comeback26,
        f"*Data version:* {SEASON} and {LIVE} are both on nflverse's December 2026 models, so they compare like for "
        f"like (see the note in section {N['trajectory']}).",
        f"Across 2024–{LIVE} (same coach and QB), Denver are {record(span['os_wins'], span['os_games'])} in one-score "
        f"games against {span['exp']:.1f} expected. The chance of {span['os_wins']:.0f} or more at their expected "
        f"rates is {pct(span['p_at_least'], 1)}.",
        ((f"**What the live check means:** the winning has continued, but the profile behind it hasn't. In 2025 "
          f"Denver were a top-{F['net_epa_rank']} team whose bounces went against them; in {LIVE} they are a "
          f"#{lv.net_epa_rank} team whose bounces rank #{lx['luck_rank']} in the league. That is the pattern the "
          "model expects to fade: the close wins now lean on chance plays rather than on underlying quality. The "
          "regression warning still stands; it just hasn't shown up in the results yet. A real late-game edge can't "
          f"be ruled out, but {int(lv.os_games)} close games is a small sample, so this is worth re-running at the "
          "end of the season.")
         if lx["luck_rank"] <= 5 and lv.net_epa_rank > F["net_epa_rank"] and luck["den_luck_2025"] < 0 else
         ("**What the live check means:** the 2026 start is the best evidence on the skill side. Some real, "
          "repeatable late-game edge that efficiency stats miss can't be ruled out. But it is only "
          f"{int(lv.os_games)} games, the 2024 record points the other way, and history says to expect close-game "
          "records to drift back toward what efficiency predicts. Worth re-running at the end of the season.")),
        *prereg_paras(R["prereg"]),
    ]))

    # A second opinion from an independent method
    mt, dtw = R["meter"], R["dtw"]
    m25, m26 = mt["by_season"][SEASON], mt["by_season"][LIVE]
    d26 = dtw[(dtw.season == LIVE) & dtw.one_score].merge(g26[["game_id", "luck_total"]], on="game_id", how="left")
    last = d26.iloc[-1]
    mtab = pd.DataFrame({
        "Game": d26.game, "Result": [f"{r} {a}-{b}" for r, a, b in zip(d26.result, d26.den_pts, d26.opp_pts)],
        "Deserve-to-win": d26.deserve_to_win.map(pct),
        "Deserved margin": d26.deserved_margin.map(lambda v: f"{v:+.1f}"),
        "Chance-play luck (WP pts)": (100 * d26.luck_total).map(lambda v: f"{v:+.0f}"),
    })
    share25 = m25["close_better_side"] / m25["close_games"]
    share26 = m26["close_better_side"] / max(m26["close_games"], 1)
    S.append(dict(id="meter", title=f"A second opinion on {LIVE}: the deserve-to-win meter", paras=[
        "Everything above rests on efficiency and win probability. This section checks the same question from a "
        "completely separate direction, using the **deserve-to-win meter** from the public nfl_simulator project "
        "(github.com/dgrifka/nfl_simulator). For a finished game it takes each team's success rate and yards per "
        "play, with takeaways folded in, turns them into likely points using weights fitted on 2016–2023, and "
        "reports how often play like that wins. 50% means an even game on the field; 80% means that team clearly "
        "played better.",
        f"**{LIVE} so far:** Denver have been the better side (above 50%) in **{m26['close_better_side']} of their "
        f"{m26['close_games']} close games**, and have gone {record(m26['close_wins'], m26['close_games'])} in them. "
        f"Play like that is normally worth about **{m26['close_deserved_wins']:.1f} wins** from those games. Over all "
        f"{m26['games']} games it is {record(m26['wins'], m26['games'])} actual against {m26['deserved_wins']:.1f} "
        f"deserved. **{SEASON}:** the better side in {m25['close_better_side']} of {m25['close_games']} close games "
        f"({m25['close_deserved_wins']:.1f} deserved wins against {m25['close_wins']} actual), and "
        f"{m25['deserved_wins']:.1f} deserved wins against {m25['wins']} over the season.",
        ((f"So by a method that shares no model with the rest of this page, the {SEASON} close wins were mostly "
          f"earned on the field, while the {LIVE} ones have run well ahead of how Denver played. That matches what "
          "efficiency and chance plays show above.")
         if share26 < share25 - 0.15 else
         f"By this method Denver's close games in {SEASON} and {LIVE} look alike: they were the better side about "
         "as often in both."),
        f"**Latest close game:** {last.game} ({last.result} {last.den_pts}-{last.opp_pts}). Deserve-to-win "
        f"{pct(last.deserve_to_win)}, chance-play luck {100 * last.luck_total:+.0f} points of win probability, so "
        + (("Denver had the better of the play and the bounces helped, but they still lost."
            if last.luck_total > 0 else "Denver had the better of the play but the bounces went against them.")
           if last.result == "L" and last.deserve_to_win > 0.5 else
           "Denver played well enough to win and the bounces went against them."
           if last.deserve_to_win > 0.5 and last.luck_total < 0 else
           "Denver played well enough to win and the bounces helped too."
           if last.deserve_to_win > 0.5 else
           "the result went Denver's way without the play to back it, and the bounces helped."
           if last.luck_total > 0 else
           "the result went Denver's way although neither the play nor the bounces favoured them."
           if last.result == "W" else "the result matched the play."),
        f"The meter is kinder to Denver's {SEASON} than the efficiency models ({m25['deserved_wins']:.1f} deserved wins "
        f"against about {den.epa_wins:.0f} expected) because the two measure different things: the meter leans on "
        f"success rate, where Denver's defence ranked #{int(pf25.loc[('Defence', 'success'), 'rank_2025'])}, while "
        f"the efficiency models use EPA, where it ranked #{def25}.",
        f"*Caveat:* this is a rebuild from that project's published formula and weights (version "
        f"{METER['version']}), not its own output. On its published example ({METER['example']['home']} in week 1 "
        f"of {SEASON}: {pct(mt['example_published'], 1)}) the rebuild gives {pct(mt['example_rebuilt'], 1)}, so read "
        "these figures to within a couple of points. In the table, *deserved margin* is the gap in likely points "
        f"and *chance-play luck* is this page's own measure from section {N['luck']}.",
    ], table=mtab))
    S.append(dict(id="trajectory", title=f"Three seasons side by side: 2024 to {LIVE}", paras=[
        trajectory_para,
        f"**Data versions.** In December 2026 nflverse rebuilt its EPA and win-probability models. All three seasons "
        f"here now use the new version. From {DATA_UPDATE['mixed_from']} to {DATA_UPDATE['date']} this page compared "
        f"{LIVE} on the new version with earlier seasons on the old one, which overstated Denver's fall in net EPA "
        f"per play since {SEASON}: {DATA_UPDATE['drop'][0]} instead of {DATA_UPDATE['drop'][1]} through week 15. The "
        "Corrections section lists what changed.",
        "*How to read the chart:* each dot is one game. A dot above zero means Denver out-played the opponent "
        "per play. The solid line smooths the last five games so a trend is easier to see; the dashed line is the "
        "season average. The orange and blue dots are the close games; they sit in the middle of the range rather "
        "than at the top, because evenly played games are the ones that tend to end close.",
        "In the table, *expected one-score wins* is what a team that efficient would normally win, *Q4/OT* is "
        "fourth-quarter and overtime efficiency, and *chance-play luck* is the measure from section "
        f"{N['luck']} (positive = bounces went Denver's way).",
    ], img=("11_denver_trajectory.png", "Dot chart of Denver's net EPA per play in every game from 2024 to 2026, "
                                         "with a rolling five-game average"), table=se))

    S += retrospective_sections(F, den, games, bk, sg, hs, binom, R, N, s24, lv)
    S.sort(key=lambda s: -1 if s["id"] == "verdict" else N[s["id"]])
    for s in S:   # number the sections in reading order
        if s["id"] != "verdict":
            s["title"] = f"{N[s['id']]}. " + re.sub(r"^\d+\. ", "", s["title"])
    return S


def prereg_paras(t: dict) -> list[str]:
    """The test written down in advance, and where it stands now."""
    th, reach, left = t["thresholds"], t["reachable"], t["games_left"]

    def spell(d: dict) -> str:   # {games: wins needed} in words
        perfect = [f"{k}-0" for n, k in d.items() if k == n]
        partial = [f"{k} of {n}" for n, k in d.items() if k is not None and k < n]
        return ((f"going {', '.join(perfect[:-1])} or {perfect[-1]}" if len(perfect) > 1 else
                 f"going {perfect[0]}" if perfect else "")
                + ((", or " if perfect else "") + f"winning at least {' or '.join(partial)}" if partial else ""))

    # Only outcomes that can still happen are listed (the thresholds themselves are the ones set in advance)
    if left and reach:
        examples = (f"with at most {t['n'] + left} qualifying games now possible, that means {spell(reach)}"
                    if len(reach) < len(th) else f"that means {spell(reach)}")
    elif left:
        examples = "no record that unusual can still be reached this season"
    elif t["n"] >= t["min_games"] and th.get(t["n"]) is not None:
        examples = f"over {t['n']} games, that means winning at least {th[t['n']]}"
    else:
        examples = ""
    test = (f"**The test, written down on {t['written']}, before any of the games it judges.** Only one-score games "
            f"from week {t['from_week']} onward count: the first {t['known_close']} close games of {LIVE} were already "
            f"known when the test was set, so they can't be used to judge it. The yardstick is {pct(t['p'])} per close "
            f"game, Denver's own expected rate from their {LIVE} efficiency at that point. **By the end of the regular "
            f"season, the finding counts as wrong for Denver if both of these are true:** (1) their close-game record "
            f"from week {t['from_week']} is one a {pct(t['p'])} team would reach less than {pct(t['alpha'])} of the time"
            + (f" ({examples})" if examples else "") + "; and (2) chance plays explain less than "
            f"{'half a win' if t['luck_max'] == 0.5 else str(t['luck_max']) + ' wins'} of it. If their record is in the normal range, the finding stands. With fewer "
            f"than {t['min_games']} close games in that stretch, there is too little to judge either way.")
    rec = record(t["wins"], t["n"])
    s, since = t["status"], f"{rec} in close games since week {t['from_week']}"
    luck_cap = "half a win" if t["luck_max"] == 0.5 else f"{t['luck_max']} wins"
    if s == "pending" and not left:
        status = (("no close games" if t["n"] == 0 else rec) + f" in close games since week "
                  f"{t['from_week']}: the regular season ended with fewer than {t['min_games']} qualifying games, so "
                  "by the rule set in advance there is **too little to judge either way**.")
    elif s == "pending":
        need = t["close_games_needed"]
        status = (f"no close games in the test window yet, with {left} regular-season games left. "
                  if t["n"] == 0 else f"{since}, with {left} regular-season games left: too few to judge yet. ")
        if need > left:
            status += (f"The test needs at least {t['min_games']} qualifying games and that can no longer happen, "
                       "so it will end as **\"too few to judge\"**.")
        else:
            must = ("the last game must be" if left == 1 else f"all {left} remaining games must be" if need == left
                    else f"at least {need} of the last {left} must be")
            status += (f"The test needs at least {t['min_games']} qualifying games, so {must} decided by "
                       f"{ONE_SCORE} points or fewer. About half of NFL games are "
                       f"({pct(t['league_one_score_share'])} in {FIT.start}–{FIT.stop - 1}), which gives roughly a "
                       f"{pct(t['p_enough_games'])} chance of enough close games"
                       + (", so **the most likely ending is \"too few to judge\"**. "
                          if t["p_enough_games"] < 0.5 else ". ")
                       + (f"Only {spell(reach)}, with chance plays explaining less than {luck_cap}, can still count "
                          "against the finding." if reach else "No remaining result can count against the finding."))
    elif s == "consistent":
        status = (f"{since}, which a {pct(t['p'])} team would reach {pct(t['p_tail'])} of the time. That is within "
                  "the normal range, so the finding stands.")
    elif s == "against":
        status = (f"{since}, which a {pct(t['p'])} team would reach only {pct(t['p_tail'], 1)} of the time, with "
                  f"chance plays explaining {t['luck']:+.1f} wins. **By the test set in advance, this counts against "
                  "the finding.**")
    else:
        status = (f"{since} is unusual ({pct(t['p_tail'], 1)} at {pct(t['p'])}), but chance plays explain "
                  f"{t['luck']:+.1f} wins of it, so by the test set in advance it doesn't count against the finding.")
    return [test, f"**Where the test stands now:** {status}"]


SECTION_ORDER = ["checks", "season", "offdef", "expected", "ranges", "binomial", "games", "decided", "closemodels",
                 "luck", "y2024", "history", "matched", "signals", "playoffs", "trajectory", "live", "meter", "robust",
                 "scorecard"]


def fmt_profile(metric: str, v: float) -> str:
    return f"{100 * v:.1f}%" if metric in ("success", "sack_rate", "qb_hit", "explosive", "third", "red_zone") \
        else f"{v:+.3f}"


def retrospective_sections(F, den, games, bk, sg, hs, binom, R, N, s24, lv):
    S = []
    log, prof, wr, cgm, near, ms, rb, y2y, po = (R[k] for k in ("log", "prof", "wr", "cgm", "near", "ms", "rb",
                                                                  "y2y", "po"))
    n_os, k_os = int(den.os_games), int(den.os_wins)
    pf_ = prof.set_index(["side", "metric"])

    # --- The season, game by game
    w = log[log.result == "W"]
    l_ = log[log.result != "W"]
    big_w = w[~w.one_score]
    top = log[log.opp_rank <= 16]
    out_played = log[log.den_net_epa < 0]
    lt = log.assign(**{
        "Game": log.game, "Opp. rank": log.opp_rank.map(lambda r: f"#{r}"),
        "Result": [f"{r} {int(a)}-{int(b)}" for r, a, b in zip(log.result, log.pf, log.pa)],
        "One-score": np.where(log.one_score, "yes", ""),
        "DEN net EPA/play": log.den_net_epa.map(lambda v: f"{v:+.3f}"),
        "Opp. net EPA/play": log.opp_net_epa.map(lambda v: f"{v:+.3f}"),
    })[["Game", "Opp. rank", "Result", "One-score", "DEN net EPA/play", "Opp. net EPA/play"]]
    S.append(dict(id="season", title="The 2025 season, game by game", paras=[
        f"Denver went {record(len(w), len(log))}. **{int(w.one_score.sum())} of the {len(w)} wins came by "
        f"{ONE_SCORE} points or fewer**; only {len(big_w)} were by more "
        f"({', '.join(f'{g} by {int(mg)}' for g, mg in zip(big_w.game, big_w.margin))}). The losses were by "
        f"{', '.join(str(int(abs(mg))) for mg in l_.margin)} points.",
        f"Opponent quality is measured by each opponent's 2025 net EPA per play (rank of 32). Against the top half "
        f"of the league Denver went {record((top.result == 'W').sum(), len(top))}; against the bottom half, "
        f"{record((log[log.opp_rank > 16].result == 'W').sum(), int((log.opp_rank > 16).sum()))}.",
        f"Per play, Denver out-played their opponent in {int((log.den_net_epa > 0).sum())} of {len(log)} games. They "
        f"were out-played in {len(out_played)} and still won {int((out_played.result == 'W').sum())} of those "
        f"({', '.join(out_played[out_played.result == 'W'].game)}). Those are the wins least likely to repeat.",
        "*How to read the chart:* each bar is one game's final margin, orange for wins and blue for losses. Bars "
        "that end inside the shaded band were one-score games.",
    ], img=("8_game_by_game.png", "Bar chart of Denver's final margin in each 2025 game"), table=lt))

    # --- Offence vs defence
    pt = prof.assign(**{
        "Side": prof.side, "Stat": prof.label,
        "2025 (rank)": [f"{fmt_profile(m, v)} (#{r})" for m, v, r in zip(prof.metric, prof.den_2025, prof.rank_2025)],
        "2024 (rank)": [f"{fmt_profile(m, v)} (#{r})" for m, v, r in zip(prof.metric, prof.den_2024, prof.rank_2024)],
        "League avg 2025": [fmt_profile(m, v) for m, v in zip(prof.metric, prof.league_2025)],
    })[["Side", "Stat", "2025 (rank)", "2024 (rank)", "League avg 2025"]]
    btot = bk.loc[games[games.result == "W"].game].sum()
    r_ = lambda side, m: int(pf_.loc[(side, m), "rank_2025"])   # noqa: E731
    S.append(dict(id="offdef", title="Where the quality came from: defence first", paras=[
        f"Ranking {ordinal(F['net_epa_rank'])} in net efficiency hides a lopsided team. **The defence was elite:** "
        f"#{r_('Defence', 'success')} in success rate allowed, #{r_('Defence', 'sack_rate')} in sack rate, "
        f"#{r_('Defence', 'qb_hit')} in QB-hit rate, #{r_('Defence', 'red_zone')} in red-zone touchdowns allowed and "
        f"#{r_('Defence', 'explosive')} in explosive plays allowed. **The offence was mid-pack:** "
        f"#{r_('Offence', 'epa')} in EPA per play, #{r_('Offence', 'pass_epa')} passing and "
        f"#{r_('Offence', 'rush_epa')} rushing, though it protected the quarterback well "
        f"(#{r_('Offence', 'sack_rate')} for fewest sacks per dropback).",
        f"The same split shows up in 2024, when the defence was #{int(pf_.loc[('Defence', 'epa'), 'rank_2024'])} in "
        f"EPA allowed and the offence #{int(pf_.loc[('Offence', 'epa'), 'rank_2024'])}. So the repeatable core of this "
        "team is its defence, and defensive efficiency is the kind of quality that tends to carry over.",
        f"**Which side delivered the close wins?** Across the {len(games[games.result == 'W'])} close wins, "
        f"fourth-quarter and overtime defence added {btot['Q4/OT defence']:+.1f} EPA and the offence "
        f"{btot['Q4/OT offence']:+.1f}"
        + (", so both sides contributed, the defence slightly more." if btot["Q4/OT defence"] >= btot["Q4/OT offence"] > 0
           else (", so both sides contributed, the offence slightly more." if btot["Q4/OT offence"] > btot["Q4/OT defence"] > 0
                 else ".")),
        "Definitions: success rate = share of plays with positive EPA; explosive = passes of 20+ yards or runs "
        "of 10+; red-zone rate = drives reaching the opponent's 20 that end in a touchdown. Pressure rate isn't "
        "in nflverse's play-by-play, so QB-hit rate stands in for it.",
    ], table=pt))

    # --- Win ranges
    wt = pd.DataFrame([
        ("From points (Pythagorean)", f"{wr['pyth_mean']:.1f}", f"{wr['pyth_80'][0]:.0f}–{wr['pyth_80'][1]:.0f}",
         pct(wr["pyth_p_actual"], 1)),
        ("From efficiency (regression)", f"{wr['epa_mean']:.1f}", f"{wr['epa_80'][0]:.1f}–{wr['epa_80'][1]:.1f}",
         pct(wr["epa_p_actual"], 1)),
        ("Game-by-game simulation", f"{wr['sim_mean']:.1f}", f"{wr['sim_80'][0]:.0f}–{wr['sim_80'][1]:.0f}",
         pct(wr["sim_p_actual"], 1)),
    ], columns=["Method", "Expected wins", "10th–90th percentile", f"Chance of {den.wins:.0f} or more"])
    mm = R["mm"]
    sim_note = (f"*Corrected on {CORRECTION['date']}.* The simulation row first read {CORRECTION['sim_mean'][0]} expected "
                f"wins and a {CORRECTION['sim_p14'][0]} chance of {den.wins:.0f} or more, when the London game was counted "
                "as an away game for Denver.")
    S.append(dict(id="ranges", title=f"How sure is “about {den.epa_wins:.0f} wins”?", paras=[
        f"{den.epa_wins:.0f} expected wins is a point estimate, not proof that Denver were exactly an "
        f"{den.epa_wins:.0f}-win team. Three ways to put a range on it:",
        f"**Points:** even a team that truly wins {pct(den.pyth_pct)} of its games (its Pythagorean rate) finishes "
        f"between {wr['pyth_80'][0]:.0f} and {wr['pyth_80'][1]:.0f} wins (10th–90th percentile) over a 17-game season. "
        f"**Efficiency:** the regression misses by about {wr['epa_resid_sd']:.1f} wins per team-season, which "
        f"gives an 80% range of {wr['epa_80'][0]:.1f}–{wr['epa_80'][1]:.1f}. **Game by game:** each of Denver's 17 "
        f"games is simulated from both teams' season-long efficiency and home field (fitted on {mm['n']:,} games, "
        f"2010–2024: a 0.1 gap in net EPA per play is worth about {mm['slope'] / 10:.1f} points of margin, home "
        f"field about {mm['home']:.1f}, and results scatter by about {mm['sd']:.0f} points around that; a game at a "
        "neutral site, such as Denver's week 6 game in London, gets no home-field edge either way).",
        f"All three agree: **Denver's underlying level was roughly {wr['sim_80'][0]:.0f} to {wr['sim_80'][1]:.0f} "
        f"wins**, and {den.wins:.0f} sits at the top end: {den.wins:.0f} or more wins happens in "
        f"{pct(wr['sim_p_actual'])} of simulated seasons, and exactly {den.wins:.0f} in "
        f"{pct(wr['sim_dist'].get(int(den.wins), 0))}. Wins come in whole numbers, so a 10th–90th percentile range "
        f"holds a little more than 80% of outcomes: {wr['sim_80'][0]:.0f}–{wr['sim_80'][1]:.0f} covers "
        f"{pct(sum(v for k, v in wr['sim_dist'].items() if wr['sim_80'][0] <= k <= wr['sim_80'][1]))} of simulated seasons. "
        f"The game-by-game simulation is a little higher ({wr['sim_mean']:.1f}) than the other two because it "
        "accounts for Denver's schedule, which included several weak opponents.",
        "*How to read the chart:* each bar is the share of simulated seasons ending with that many wins. The "
        "orange bar is what actually happened.",
        sim_note,
    ], img=("9_win_range.png", "Histogram of simulated win totals"), table=wt))

    # --- Close-game expectations, four ways
    ct = pd.DataFrame([
        ("Actual", f"{k_os}", pct(k_os / n_os), "", ""),
        ("Coin flip", f"{0.5 * n_os:.1f}", "50%", pct(binom["coin"], 1), f"{cgm['coin_log_loss']:.3f}"),
        ("Season efficiency only", f"{binom['p_hat'] * n_os:.1f}", pct(binom["p_hat"]), pct(binom["expected"], 1), ""),
        ("A. Full-season efficiency of both teams + home", f"{cgm['A']['den_exp_wins']:.1f}",
         pct(cgm["A"]["den_rate"]), pct(cgm["A"]["p_at_least_actual"], 1), f"{cgm['A']['log_loss']:.3f}"),
        ("B. Pregame strength (2024 efficiency) + home", f"{cgm['B']['den_exp_wins']:.1f}",
         pct(cgm["B"]["den_rate"]), pct(cgm["B"]["p_at_least_actual"], 1), f"{cgm['B']['log_loss']:.3f}"),
        ("C. B + 2024 late-game QB play and 4th-quarter defence", f"{cgm['C']['den_exp_wins']:.1f}",
         pct(cgm["C"]["den_rate"]), pct(cgm["C"]["p_at_least_actual"], 1), f"{cgm['C']['log_loss']:.3f}"),
    ], columns=["Model", f"Expected close wins (of {n_os})", "Win rate", f"Chance of {k_os}+", "Look-back log loss"])
    ct_before = pd.DataFrame(CORRECTION["closemodels_before"], columns=[
        "Model", f"Expected close wins (of {n_os})", "Win rate", f"Chance of {k_os}+", "Out-of-sample log loss"])
    S.append(dict(id="closemodels", title="Close-game expectations, four ways", paras=[
        "The earlier estimate (58%) only used Denver's own efficiency. A sharper version models every one-score "
        f"game from {PBP_FIRST + 1} to 2024 ({cgm['n_games']:,} games) using **both** teams' strength and home "
        "field (home +1, away −1, neutral site 0), then applies it to Denver's 13. Model A uses each team's "
        "full-season efficiency; model B uses only what was known before the season (the previous year's "
        "efficiency); model C adds last season's late-game quarterback play and fourth-quarter defence, to test "
        "whether late-game ability carries over. Model A's efficiency figures include the game being predicted, so "
        "it describes the season in hindsight and is not a forecast.",
        f"Every version expects Denver to win **{min(cgm[k]['den_exp_wins'] for k in 'ABC'):.1f}–"
        f"{max(cgm[k]['den_exp_wins'] for k in 'ABC'):.1f}** of the 13, not 11. Model A is higher than the "
        "earlier estimate because Denver's close games included several weak opponents.",
        f"**Does late-game ability repeat?** Model C does no better than model B in a look-back test, where each "
        f"season is scored by a model fitted on all the other seasons, earlier and later (log loss "
        f"{cgm['C']['log_loss']:.5f} vs {cgm['B']['log_loss']:.5f}; lower is "
        f"better, a coin flip scores {cgm['coin_log_loss']:.3f}). In other words, a team's late-game numbers one "
        "year tell you essentially nothing extra about its close games the next. That is the direct test of "
        "whether some teams have a repeatable close-game edge, and across the league the answer is no.",
        "Log loss measures how good a model's probabilities are; lower is better. Starting field position and "
        "in-game quarterback changes aren't in these pregame models.",
        f"*Corrected on {CORRECTION['date']}.* These models first handled home and away inconsistently, which "
        f"overstated Denver's away games; the range was first published as {CORRECTION['closemodels_range'][0]}. "
        "The original table is kept below, and the full note is under Corrections at the end.",
    ], table=ct, table2=(f"As first published (before the correction of {CORRECTION['date']})", ct_before)))

    # --- 2024 vs 2025
    y = y2y.set_index("Stat")
    a_, b_ = "2024", str(SEASON)
    num = lambda row, yr: float(str(y.loc[row, yr]).split()[0].rstrip("%"))   # noqa: E731
    q24, q25 = (num("Close games: EPA per game, Q4/OT offence + defence", yr) for yr in (a_, b_))
    t24, t25 = (num("Close games: EPA per game, turnovers + kicks", yr) for yr in (a_, b_))
    c24, c25 = (num("Close games: chance-play luck per game (WP pts)", yr) for yr in (a_, b_))
    qb24, qb25 = (num("QB EPA per dropback, late & close", yr) for yr in (a_, b_))
    go24, go25 = (int(str(y.loc["4th-down tries (converted)", yr]).split()[0]) for yr in (a_, b_))
    pd24, pd25 = (int(y.loc["Point differential", yr]) for yr in (a_, b_))

    def cmp(x24, x25, tol, better="higher"):
        if abs(x25 - x24) <= tol:
            return "about the same"
        return "better in 2024" if (x24 > x25) == (better == "higher") else "better in 2025"

    process = [
        f"fourth-quarter/overtime EPA per close game: {q24:+.1f} in 2024, {q25:+.1f} in 2025 ({cmp(q24, q25, 1.0)})",
        f"quarterback EPA per dropback late in close games: {qb24:+.3f} vs {qb25:+.3f} ({cmp(qb24, qb25, 0.02)})",
        f"turnovers and kicks per close game: {t24:+.1f} vs {t25:+.1f} ({cmp(t24, t25, 1.0)})",
        f"chance-play luck per close game: {c24:+.0f} vs {c25:+.0f} win-probability points ({cmp(c24, c25, 5)})",
        f"point differential: {pd24:+d} vs {pd25:+d} ({cmp(pd24, pd25, 10)})",
    ]
    tally = {k: sum(p.endswith(f"({k})") for p in process)
             for k in ("better in 2024", "about the same", "better in 2025")}
    S.append(dict(id="y2024", title="Same team, opposite results: 2024 vs 2025", paras=[
        f"This is the clearest evidence in the whole analysis. In 2024 the same coach and quarterback went "
        f"**{s24.os_record}** in one-score games; in 2025, **{record(den.os_wins, n_os)}**. Their efficiency barely "
        f"moved ({s24.net_epa:+.3f} net EPA per play in 2024, {den.net_epa:+.3f} in 2025), and the defence was "
        "elite both years.",
        "**What changed in the close games?** Comparing how Denver actually played in them: " + "; ".join(process) + ".",
        f"Of these {len(process)} measures, {word(tally['better in 2024'])} favoured 2024, "
        f"{word(tally['about the same'])} {'was' if tally['about the same'] == 1 else 'were'} about the same and "
        f"{word(tally['better in 2025'])} favoured 2025. "
        + (f"**How Denver played in close games barely changed, or was better in 2024, yet the results flipped from "
           f"{s24.os_record} to {record(den.os_wins, n_os)}.** That is what results that don't repeat look like."
           if tally["better in 2025"] <= 1 else
           "The swing lines up partly with how Denver played, but much of it is in results rather than "
           "measurable performance."),
        f"**Did coaching decisions change?** 4th-down aggressiveness was "
        f"{'similar' if abs(go24 - go25) <= 3 else 'different'} ({go24} tries in 2024, {go25} in 2025). Late-game "
        "play-calling can't be measured directly in play-by-play data. One thing did change: 2025 had "
        f"{y.loc['Games decided by 3 points or fewer', b_].split()[0]} games decided by 3 points or fewer, against "
        f"{y.loc['Games decided by 3 points or fewer', a_].split()[0]} in 2024.",
        "*How to read the chart:* each dot is one game's final margin; dots inside the shaded band were one-score "
        "games. Same band, same team quality, opposite colours.",
    ], img=("10_2024_vs_2025.png", "Dot plot of game margins in 2024 and 2025"), table=y2y))

    # --- Matched historical comparison
    nt = near.assign(**{
        "Team": near.team + " " + near.season.astype(str),
        "Record (close)": [f"{record(w_, int(g))} ({record(ow, int(og))})"
                           for w_, g, ow, og in zip(near.wins, near.games, near.os_wins, near.os_games)],
        "Net EPA/play": near.net_epa.map(lambda v: f"{v:+.3f}"),
        "Pt diff/game": near.pd_pg.map(lambda v: f"{v:+.1f}"),
        "Next year (close)": [f"{record(w_, int(g))} ({record(ow, int(og))})" for w_, g, ow, og in
                              zip(near.wins_next, near.games_next, near.os_wins_next, near.os_games_next)],
    })[["Team", "Record (close)", "Net EPA/play", "Pt diff/game", "Next year (close)"]]
    S.append(dict(id="matched", title="Teams that looked like Denver 2025", paras=[
        f"Picking teams by extreme close-game records shows regression in general. A sharper question is what "
        f"happened to teams with **Denver's whole profile**. These are the {ms['k']} team-seasons from 2010 to 2024 "
        "closest to Denver 2025 on net EPA per play, point differential per game, one-score win % and overall win %.",
        f"They averaged {ms['wins17']:.1f} wins (per 17 games) and won {pct(ms['os_pct'])} of close games. "
        f"**The next season they averaged {ms['wins17_next']:.1f} wins** (range {ms['next_min']:.0f}–"
        f"{ms['next_max']:.0f}) and won {pct(ms['os_pct_next'])} of close games; {ms['fewer_next']} of {ms['k']} won "
        "fewer games. That is the most realistic baseline for a team built like Denver 2025.",
    ], table=nt))

    # --- Playoffs
    pt_ = po.assign(**{
        "Game": po["round"] + " vs " + po.opp + " (#" + po.opp_rank.astype(str) + ")",
        "Result": [f"{r} {a}-{b}" + (" OT" if o else "") for r, a, b, o in zip(po.result, po.den_pts, po.opp_pts, po.overtime)],
        "Net EPA/play": po.net_pp.map(lambda v: f"{v:+.3f}"),
        "TO margin": po.to_margin.map(lambda x: f"{x:+d}" if x else "0"),
        "Q4/OT EPA": (po.q4_off_epa + po.q4_def_epa).map(lambda v: f"{v:+.1f}"),
        "Chance-play luck": (100 * po.luck).map(lambda v: f"{v:+.0f}"),
        "Lowest win %": po.min_wp.map(pct),
    })[["Game", "Result", "Net EPA/play", "TO margin", "Q4/OT EPA", "Chance-play luck", "Lowest win %"]]
    paras = [f"The playoffs don't decide whether a {den.wins:.0f}-{den.games - den.wins:.0f} regular season was "
             "sustainable, but they show how the team looked against playoff-level opponents. Regular-season "
             f"benchmarks: net EPA per play {den.net_epa:+.3f}; fourth-quarter/overtime EPA in close games "
             f"{R['reg_q4']:+.1f} per game."]
    for r in po.itertuples():
        paras.append(
            f"**{r.round} vs {r.opp} ({r.result} {r.den_pts}-{r.opp_pts}{', overtime' if r.overtime else ''}).** "
            f"Net EPA per play {r.net_pp:+.3f}, turnover margin {r.to_margin:+d}, fourth-quarter/overtime EPA "
            f"{r.q4_off_epa + r.q4_def_epa:+.1f}, chance-play luck {100 * r.luck:+.0f} win-probability points, "
            f"lowest win chance {pct(r.min_wp)}. Biggest swing in Denver's favour: "
            f"{re.sub(r'^Q\d: (\([^)]*\) )*', '', r.top_play)[:110].rstrip()}…"
            + (f" **Context:** {R['po_qb'][r.game_id]} The game still counts in every total here: dropping a "
               "result after the fact because of an injury would be cherry-picking." if r.game_id in R["po_qb"] else ""))
    follows_to = all((r.to_margin > 0) == (r.result == "W") for r in po.itertuples() if r.to_margin)
    paras.append(
        f"Across the two games Denver's net EPA per play averaged {po.net_pp.mean():+.3f}, well below their "
        f"regular-season {den.net_epa:+.3f}" + (
            "; in both, the result followed the turnover margin." if follows_to and len(po) > 1 else "."))
    S.append(dict(id="playoffs", title="The 2025 playoffs", paras=paras + [
        "Chance-play luck and turnover margin are from Denver's point of view; positive helped Denver."], table=pt_))

    # --- Robustness
    th = pd.DataFrame(rb["thresholds"])
    tt = th.assign(**{
        "Close game = decided by": th.points.map(lambda p: f"{p} points or fewer"),
        "Denver 2025": th.den_record, "Expected rate": th.exp_pct.map(pct),
        "Chance of that record or better": th.p_at_least.map(lambda p: pct(p, 1)),
        "Year-to-year r": th.r.map(lambda v: f"{v:.2f}"),
    })[["Close game = decided by", "Denver 2025", "Expected rate", "Chance of that record or better", "Year-to-year r"]]
    wn = rb["windows"]
    ro = rb["rolling"]
    loo = R["loo"]
    S.append(dict(id="robust", title="Do the findings survive different choices?", paras=[
        "**Different definitions of a close game** (table). With any cut-off from 7 to 10 points, close-game "
        "records barely repeat and Denver's record stays unusual. With the tightest cut-off, 3 points or fewer, "
        f"Denver went {th.loc[th.points == 3, 'den_record'].iloc[0]}, which is **not** unusual "
        f"({pct(th.loc[th.points == 3, 'p_at_least'].iloc[0])} chance). So the over-performance sits in games "
        "decided by 4–8 points, which in practice means a late score or stop, and the conclusion depends partly "
        "on where the line is drawn.",
        f"**Different historical periods** (each season compared with the next). Close-game win % barely repeats "
        f"for seasons {wn[0]['period']} (r = {wn[0]['r']:.2f}, n = {wn[0]['n_pairs']}) and {wn[1]['period']} "
        f"(r = {wn[1]['r']:.2f}, n = {wn[1]['n_pairs']}). Teams "
        f"that won at least 75% of 8+ close games fell from {pct(wn[0]['hot_pct'])} to {pct(wn[0]['hot_pct_next'])} "
        f"the next year in the first period ({wn[0]['hot_n']} teams) and from {pct(wn[1]['hot_pct'])} to "
        f"{pct(wn[1]['hot_pct_next'])} in the second ({wn[1]['hot_n']} teams).",
        f"**Historical check using full-season efficiency.** For every season from 2015 to {SEASON}, the "
        "efficiency model was refitted using only earlier seasons and then applied to that season's own "
        "full-season efficiency. So it checks how well efficiency explains a team's wins; it is not a preseason "
        f"forecast. It misses by {ro['mae']:.2f} wins on average across {ro['n_mae']} team-seasons (2015–{SEASON}). "
        f"Its estimate for Denver 2025 was {ro['den_pred']:.1f}; {ro['n_gap_ge']} of {ro['n']} team-seasons from 2015 "
        f"to {SEASON - 1} ({pct(ro['share_gap_ge'], 1)}) beat their estimate by {ro['den_gap']:.1f} wins or more.",
        f"**Each game removed from its own inputs.** Model A in section {N['closemodels']} uses full-season "
        f"efficiency, so every game helps to predict itself. Removing each of Denver's {n_os} close games from both "
        f"teams' season averages barely moves the expectation ({loo['full']:.2f} to {loo['den_removed']:.2f} close "
        f"wins). Doing the same for all {loo['n_games']:,} games the model is fitted on, and refitting, "
        f"gives **{loo['all_removed_refit']:.1f}**. Denver won {k_os}. Both versions still use later games from the "
        "same season, so this is a look-back check too.",
        "**Different model specifications.** Expected wins for Denver 2025: " + "; ".join(
            f"{s['model']} {s['den_exp_wins']:.1f}" for s in rb["specs"]) + f"; best-fitting Pythagorean exponent "
        f"{F['pyth_check']['den_best']:.1f}. The estimate barely moves.",
    ], table=tt))

    # --- Scorecard
    sct = pd.DataFrame(R["scorecard"], columns=["Confidence", "Finding", "Evidence"])
    S.append(dict(id="scorecard", title="Final verdict: what the evidence establishes", paras=[
        "The evidence on each side, then what the data shows clearly and what it can't settle:",
    ], img=("7_verdict.png", "Verdict panel listing the evidence for skill and for luck"), table=sct, scorecard=True))
    return S


def method_md(wp_stats: dict, pc: dict, pyth_wins: float, ov: dict, manifest: str) -> str:
    pairs = "; ".join(f"{n} under both “{k.replace(' + ', '” and “')}”" for k, n in ov["pairs"].items())
    return f"""### Method, assumptions and limits

**Data.** nflverse schedules ({HIST_FIRST}–{LIVE}), play-by-play ({PBP_FIRST}–{LIVE}) and FTN charting
({FTN_FIRST}–{LIVE}), loaded with `nflreadpy`. Regular season unless stated. Relocated teams (OAK→LV, SD→LAC,
STL→LA) keep one code so "next season" follows the franchise. All models are fitted on {FIT.start}–{FIT.stop - 1},
so Denver 2025 is never used to fit the model that judges it. The exact input files behind this release
(SHA-256, row count and save time of each, plus the package versions) are listed in `{manifest}`; nflverse
revises past seasons from time to time, so a rebuild from a fresh download can differ slightly. Every season here uses
the expected-points and win-probability models nflverse released in December 2026 (see the correction of
{DATA_UPDATE['date']}).

**Definitions.** One-score game: final margin of 8 points or fewer. EPA per play: passes and runs only
(the standard nflverse filter). Net EPA per play = offence EPA/play − defence EPA/play allowed.
Pythagorean exponent {PYTH_EXP}: the standard NFL value from Daryl Morey's original work, not fitted here. Checked
against {FIT.start}–{FIT.stop - 1} ({pc['n']} team-seasons, exponents 1.5–3.5): the best fit is {pc['best']:.2f}
(typical error {pc['rmse_best']:.2f} wins per season vs {pc['rmse_std']:.2f} for {PYTH_EXP}), which moves Denver's
expected wins by {pc['den_best'] - pyth_wins:+.1f}.

**High-leverage luck — assumptions.**
- nflverse publishes win probability (WP) only for what actually happened. For the outcome that didn't happen
  (e.g. the fumble that the *other* team recovered), the WP comes from a stand-in model trained to reproduce
  nflverse's WP from the game state ({WP_TRAIN.start}–{WP_TRAIN.stop - 1} plays, gradient boosting). Tested on
  every 2025 play (n = {wp_stats['n_test']:,}), it differs from nflverse's own WP by {wp_stats['mae_pts']:.1f}
  percentage points on average (90% of plays within {wp_stats['p90_err_pts']:.1f}).
- **Overtime after a score is the exception.** The stand-in model isn't told the rule that gives both teams the
  ball in overtime. On the {wp_stats['n_ot_untied']} plays in 2025 after a team had scored there, it and nflverse
  disagree by {wp_stats['ot_untied_mae_pts']:.0f} points on average. (nflverse's own earlier model had the same gap,
  and showed Denver at 8% while leading Washington by 7; its December 2026 model fixes that.) So "lowest win chance", the win-probability
  charts and the biggest-swing plays leave those moments out, and the luck total is reported with and without them.
- The alternative outcome is placed simply: a lost fumble gives the other team the ball at the same spot;
  an interception happens at the target spot with no return; a missed kick gives the ball back at the spot of
  the kick; a made kick or a failed/converted 4th down is followed by a standard kickoff or change of
  possession. Returns, penalties and clock effects on the hypothetical branch are ignored.
- "Normal rates" come from the league: fumble recovery split by scrimmage vs special teams ({PBP_FIRST}–2024),
  field-goal make rate by 5-yard distance band in the same season, extra-point rate in the same season,
  interception rate for interception-worthy vs other throws (FTN, {FTN_FIRST}–2024), 4th-down conversion rate by
  yards to go ({FIT.start}–{FIT.stop - 1}).
- Only *opponents'* kicks count as luck for Denver (Denver's own kicking is treated as skill). Plays with an
  accepted penalty are left out of the interception and 4th-down groups because the flag settled them.
- Adding up win-probability changes treats each chance play as independent and assumes the rest of the game would
  have gone the same way. In reality teams change their play-calling after a big swing. The game simulation
  shares this assumption.
- Some plays are counted under two kinds of luck. In Denver's {SEASON} close games that is {ov['overlaps']} of
  {ov['plays']:,} plays ({pairs}). The replay draws each kind separately, so on those plays it can combine
  outcomes that couldn't both happen. How much this moves the result, and in which direction, has not been
  measured; a version that draws one outcome per play is planned.

**Deserve-to-win cross-check.** Method and weights are from nfl_simulator v{METER['version']} by dgrifka
(MIT licence, {METER['url']}); the code here is a rebuild from its published formula. Plays counted: regular-season
passes and runs with an EPA value, no two-point tries. Per team: success rate = (own successes + takeaways the
offence lost EPA on) ÷ (own plays + takeaways); yards per play = (own yards + takeaway return yards) ÷ own plays.
Likely points = {METER['mean'][0]:.2f} + {METER['mean'][1]:.2f} × success rate + {METER['mean'][2]:.2f} × yards per play. The share
is the average over {METER['draws']:,} draws (weights, success rate and yards per play each drawn from their own
uncertainty) of Φ(margin ÷ {METER['sigma']}). It uses no win probability and no charting data.

**Limits.**
- Small samples everywhere: 13 close games in 2025, {LIVE} still in progress. The history group is only teams with
  9+ close wins.
- "Luck" here means *doesn't repeat*, not *random*. Winning fourth quarters takes real players making real plays;
  the point is that it doesn't carry over from year to year, so it can't be relied on.
- FTN's "interception-worthy" label is a human charting judgement. Starting kickoff field position is a
  league median. 4th-down conversion rates are league-wide, not adjusted for opponent.
- Efficiency doesn't capture everything a coach controls (clock management, timeouts, late-game play-calling).
  Those may be real skills the models miss.
"""


def bold_md_to_html(t: str) -> str:
    t = _h.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)


def write_readme(S, F, method: str):
    body = [f"*Analysis by {AUTHOR}. Generated by `analysis.py` from nflverse data, {F['updated']}. "
            f"Web page: {PAGE_URL}*\n"]
    for s in S:
        body.append(f"### {s['title']}\n")
        body += [p + "\n" for p in s["paras"]]
        for im in (s.get("img"), s.get("img2")):
            if im:
                body.append(f"![{im[1]}](figures/{im[0]})\n")
        if s.get("table") is not None:
            body.append(md_table(s["table"]) + "\n")
        if s.get("table2"):
            body.append(f"**{s['table2'][0]}**\n")
            body.append(md_table(s["table2"][1]) + "\n")
    body.append(method)
    text, table, notes = data_update_md()
    body.append("### Corrections\n\n" + text + "\n\n" + md_table(table) + "\n\n" + notes + "\n- **Original tables.** Every "
                f"table and figure as published on {DATA_UPDATE['last_release']} is kept [here]({ORIGINALS_URL}).\n\n"
                + corrections_md())
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->"
    new = start + "\n" + "\n".join(body) + "\n" + end
    text = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: new, text, flags=re.S)
    readme.write_text(text, encoding="utf-8")


PAGE_CSS = """
:root{--bg:#0b0f17;--ink:#e8ecf3;--muted:#aab3c3;--navy:#e8ecf3;--orange:#FB4F14;--blue:#79aefc;
--line:#283142;--line-strong:#3b4760;--soft:#141a25;--soft-2:#1b2230;--good:#3fbf6a;color-scheme:dark}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif;overflow-wrap:break-word}
main{max-width:760px;margin:0 auto;padding:28px 16px 64px}
.kicker{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--orange);font-weight:700;margin:0}
h1{font-size:clamp(30px,7vw,42px);line-height:1.1;color:var(--navy);margin:6px 0 12px}
h2{font-size:22px;line-height:1.25;color:var(--navy);margin:44px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
p{margin:0 0 14px}
.lede{font-size:19px;color:var(--ink)}
.byline{color:var(--muted);font-size:14px;margin-bottom:18px}
.byline strong{color:var(--ink)}
.brief{background:var(--soft);border:1px solid var(--line);border-top:4px solid var(--blue);
border-radius:0 0 10px 10px;padding:14px 16px;margin:0 0 22px}
.brief-h{font-size:13px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--blue);margin:0 0 10px}
.brief:not([open]) .brief-h{margin:0}
details.brief{margin:0 0 18px;scroll-margin-top:12px}
.quick{display:grid;margin:0 0 18px;background:var(--soft);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.quick a{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:11px 14px;font-weight:600;
font-size:15.5px;text-decoration:none;border-bottom:1px solid var(--line)}
.quick a:last-child{border-bottom:0}
.quick a::after{content:"›";color:var(--muted);font-size:20px;line-height:1}
.quick a:hover{background:var(--soft-2)}
@media(min-width:700px){.quick{grid-template-columns:repeat(3,1fr)}
.quick a{border-bottom:0;border-right:1px solid var(--line)}.quick a:last-child{border-right:0}}
.brief dl{margin:0;display:grid;grid-template-columns:1fr;gap:2px 16px;font-size:15.5px;line-height:1.5}
.brief dt{font-weight:700;color:var(--navy);margin-top:8px}
.brief dt:first-child{margin-top:0}
.brief dd{margin:0}
@media(min-width:640px){.brief dl{grid-template-columns:150px 1fr;gap:10px 16px}.brief dt{margin-top:0}}
.tiles{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:22px 0}
@media(min-width:640px){.tiles{grid-template-columns:repeat(4,1fr)}}
.tile{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile .v{font-size:28px;font-weight:700;color:var(--navy);line-height:1.1}
.tile .l{font-size:13px;color:var(--muted);line-height:1.35;margin-top:4px}
.verdict{border-left:4px solid var(--orange);background:var(--soft);padding:14px 16px;border-radius:0 10px 10px 0;
font-size:18px;margin:8px 0 18px}
figure{margin:18px 0 22px}
figure a{display:block}
figure img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:8px}
figcaption{font-size:13px;color:var(--muted);margin-top:6px}
.note{font-size:15.5px;background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.note.live{border-left:4px solid var(--blue);border-radius:0 10px 10px 0}
.toc{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:20px 0 8px}
.toc-h{font-size:13px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
.toc ul{list-style:none;padding:0;margin:0;font-size:15px;line-height:1.45}
.toc li{margin:0 0 4px}
@media(min-width:700px){.toc ul{columns:2;column-gap:28px}.toc li{break-inside:avoid}}
section{scroll-margin-top:12px}
.tbl{overflow-x:auto;margin:10px 0 22px;-webkit-overflow-scrolling:touch;background:var(--soft);
border:1px solid var(--line);border-radius:8px}
.tbl tr:last-child td{border-bottom:0}
.tbl:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:600;font-size:12.5px;background:var(--soft-2)}
td.num,th.num{text-align:right}
td:first-child,th:first-child{white-space:normal;min-width:10em}
.score{background:var(--soft);border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:0 10px 10px 0;padding:12px 14px;margin:12px 0}
.score.high{border-left-color:var(--good)}
.score.still{border-left-color:var(--orange)}
.score .badge{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;
color:var(--muted);margin-bottom:4px}
.score .finding{font-weight:700;color:var(--navy);margin-bottom:6px}
.score p{margin:0 0 4px;font-size:15.5px}
ul{padding-left:20px}
li{margin-bottom:6px}
.small{font-size:14.5px;color:var(--muted)}
details{margin:12px 0 18px}
summary{cursor:pointer;color:var(--blue);font-weight:600}
footer{margin-top:48px;padding-top:16px;border-top:1px solid var(--line);font-size:14px;color:var(--muted)}
a{color:var(--blue)}
figure a[data-full]{cursor:zoom-in}
html:has(dialog.lightbox[open]){overflow:hidden}
dialog.lightbox{padding:0;border:0;margin:0;width:100vw;height:100vh;max-width:none;max-height:none;
background:rgba(12,14,18,.94);overflow:hidden}
dialog.lightbox::backdrop{background:rgba(0,0,0,.6)}
.lb-inner{height:100%;overflow:auto;padding:60px 12px 24px;-webkit-overflow-scrolling:touch}
.lb-inner img{display:block;margin:0 auto;width:100%;max-width:1100px;height:auto;border-radius:8px;
background:var(--soft);cursor:zoom-in}
.lb-inner img.zoom{width:200%;max-width:2200px;margin:0;cursor:zoom-out}
@media(min-width:700px){.lb-inner{padding:64px 7vw 40px}}
.lb-close{position:fixed;top:10px;right:12px;width:44px;height:44px;border:1px solid var(--line-strong);border-radius:22px;background:var(--soft-2);
color:var(--ink);font-size:28px;line-height:1;cursor:pointer;box-shadow:0 2px 8px rgba(0,0,0,.3)}
.lb-hint{position:fixed;top:20px;left:16px;right:70px;margin:0;color:#fff;font-size:13px;opacity:.85}
/* Desktop: tables, tiles and boxes use 928px; running text keeps its 728px line; a chart grows only while
   it still fits on one screen: --hw is its height over its width, set on each figure by chart_html() */
@media(min-width:1000px){main{max-width:960px}
main>p,section>p,section>ul,section>ol,details>p,details>ul,details>ol,h1,figcaption{max-width:728px}
main>p.note,section>p.note,.score{max-width:none;padding-right:calc(100% - 728px)}
figure{max-width:clamp(728px,calc(94vh / var(--hw,1)),928px)}}
"""


def md_block_to_html(md: str) -> str:
    """Tiny converter for the method block (headings, paragraphs, bullet and numbered lists)."""
    out, para, lst = [], [], None

    def flush():
        nonlocal para, lst
        if para:
            out.append(f"<p>{bold_md_to_html(' '.join(para))}</p>")
            para = []
        if lst:
            tag, items = lst
            out.append(f"<{tag}>" + "".join(f"<li>{bold_md_to_html(i)}</li>" for i in items) + f"</{tag}>")
            lst = None

    for line in md.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("### "):
            flush()
            out.append(f"<h2>{bold_md_to_html(s[4:])}</h2>")
        elif s.startswith("- ") or re.match(r"^\d+\. ", s):
            tag = "ul" if s.startswith("- ") else "ol"
            if para:
                flush()
            if lst is None or lst[0] != tag:
                flush()
                lst = (tag, [])
            lst[1].append(re.sub(r"^(- |\d+\. )", "", s))
        elif lst is not None:
            lst[1][-1] += " " + s
        else:
            para.append(s)
    flush()
    return "\n".join(out)


def live_callout(F: dict) -> str:
    """One-line 2026 update for the top of the page; each clause only appears if the data supports it."""
    lv = next(r for r in F["denver_by_season"] if r["season"] == LIVE)
    lx = F["live_detail"]
    bits = []
    if lv["net_epa_rank"] > F["net_epa_rank"]:
        bits.append(f"efficiency is down to #{lv['net_epa_rank']} (from #{F['net_epa_rank']} in {SEASON})")
    if lx["luck_rank"] <= 5:
        bits.append(f"their chance-play luck ranks #{lx['luck_rank']} of {lx['luck_teams']}")
    return (f"**{LIVE} so far:** {lv['record']} overall and {lv['os_record']} in close games"
            + (", but " + " and ".join(bits) + "." if bits else ".")
            + f" A test of the finding for the rest of the season was written down on {F['prereg']['written']}.")


def correction_callout() -> str:
    """Short pointer to the corrections, newest first, for the top of the page."""
    c, d = CORRECTION, DATA_UPDATE
    return (f"**Correction, {d['date']}:** nflverse rebuilt its EPA and win-probability models, and this page had "
            f"been comparing {LIVE} on the new version with earlier seasons on the old one. Every season now uses the "
            f"new version: Denver's {SEASON} estimate moved from {d['epa_wins'][0]} to {d['epa_wins'][1]} wins. "
            f"**Correction, {c['date']}:** an outside review found an error in how the close-game models in section "
            f"{SECTION_ORDER.index('closemodels')} handled home and away games. It is fixed: Denver's expected close "
            f"wins there moved from {c['closemodels_range'][0]} to {c['closemodels_range'][1]} of 13. The main "
            "conclusion is unchanged by either.")


def data_update_md() -> tuple[str, pd.DataFrame, str]:
    """The data-version correction: text, before/after table, and the closing notes."""
    d, n = DATA_UPDATE, SECTION_ORDER.index
    text = f"""**{d['date']}. Every season moved to one version of nflverse's models.** In December 2026 nflverse rebuilt
its expected-points (EPA) and win-probability models and re-released past seasons. From {d['mixed_from']} this page
compared {LIVE} on the new version with 2010–2025 on the old one. That overstated the fall in Denver's efficiency since
{SEASON}, and made their fourth-quarter play through week 15 look worse than in {SEASON} when it was level. Every season now uses the new
version, which also includes nflverse's small fixes to older plays. The main conclusion is unchanged: about 11 wins of
quality against 14 actual."""
    table = pd.DataFrame(d["rows"], columns=["Figure", f"As published {d['last_release']}", "New version"])
    notes = f"""- **One finding changed (sections {n('offdef')} and {n('decided')}).** Late in the 11 close wins, the offence
  added slightly more than the defence. On the old version it was the other way round.
- **The {LIVE} test (section {n('live')}).** The thresholds written down on {PREREG['written']} are unchanged.
- **Overtime (method notes).** The old win-probability model misjudged overtime after a score. The new one doesn't,
  so the reason given for leaving those plays out has been updated. The rule itself is the same.
- **Both columns use the same games** (through week 15), so the table shows only the effect of the version. New games
  added since then are not a correction."""
    return text, table, notes


def corrections_md() -> str:
    """The dated correction in full: what was wrong, what changed, and what did not."""
    c, n = CORRECTION, SECTION_ORDER.index
    ch = c["closemodels_change"]
    return f"""**{c['date']}.** An outside review rebuilt this analysis independently and checked it line by line
against the code. The main conclusion held up (about 11 wins of quality against 14 actual), but it found the
problems below. Each is fixed, and where a number changed the figure first published is shown next to the new one.

- **Home and away in the close-game models (section {n('closemodels')}).** The home-field effect was split across two
  terms and only one of them was reversed for away games. So Denver's away games were treated as if played on neutral
  ground, and the two teams' chances in a game added up to 102–104% instead of 100%. Now the site is +1 at home, −1
  away and 0 at a neutral site (Denver's week 6 game against the Jets was in London), and the run stops if any game's
  two win chances don't add up to 100%. Denver's expected close wins of 13: model A {ch['A'][0]} → {ch['A'][1]},
  model B {ch['B'][0]} → {ch['B'][1]}, model C {ch['C'][0]} → {ch['C'][1]}. The original table is kept in that section.
- **Neutral site in the season simulation (section {n('ranges')}).** The same site rule now applies there, so the
  London game no longer counts as a road game. Average simulated wins {c['sim_mean'][0]} → {c['sim_mean'][1]}; chance
  of 14 or more {c['sim_p14'][0]} → {c['sim_p14'][1]}; the 9–14 range is unchanged.
- **Counting one-score games (section {n('expected')}).** "{c['os_games'][0]} one-score games" counted every game once
  for each team. It is {c['os_games'][1]} games ({c['os_games'][0]} team appearances). No result changes.
- **"Out of sample" in section {n('closemodels')}.** That test scores each season with a model fitted on all the other
  seasons, later ones included, and model A uses full-season efficiency that includes the game being predicted. It is
  now called a look-back test. The test itself is the same.
- **The replay of chance plays (section {n('luck')})** is now headed "sensitivity check", because it starts from the
  actual results and is not an estimate of Denver's chance of going 11-2.
- **The {LIVE} test (section {n('live')}).** The thresholds written down on {PREREG['written']} are unchanged. The
  wording now lists only the outcomes that can still happen, and says plainly when the most likely ending is too few
  close games to judge.

A second script, `verify.py`, now also checks the one-score game count and the home/away symmetry, which its earlier
checks would not have caught.

**{REVISION['date']}. Wording and checks after a second outside review. No published figure changed.**

- **Headline.** It no longer says the roughly 3 extra wins came from late-game results. The gap between 14 wins and
  about 11 expected is real, but the data can't split it between execution, coaching, opponents and chance. It
  first read: "{REVISION['verdict_before']}"
- **Section {n('robust')}.** "Rolling, out-of-sample forecasts" is now "historical check using full-season
  efficiency", because each season's own efficiency is the input. Both sample sizes are shown.
- **Ranges.** "Middle 80%" is now "10th–90th percentile", since whole-number ranges hold a little more than 80%,
  and "14 or more" is kept apart from "exactly 14".
- **Added.** Late-game EPA in each close win with a league benchmark (section {n('decided')}); a check that removes
  each game from its own inputs (section {n('robust')}); a note that some plays count under two kinds of luck
  (method notes); and a record of the exact input files behind each release.
- **Rebuilding from saved data** now stops if a file is missing, instead of downloading a newer one.
"""


def recruiter_brief(F: dict) -> str:
    """Short summary for a recruiter or hiring manager: what the work rests on and how it was checked."""
    sc = F["scale"]
    rows = [
        ("Based on", f"Public nflverse data only: {sc['games']:,} NFL games ({HIST_FIRST}–{LIVE}) and "
                     f"{sc['plays']:,} plays ({PBP_FIRST}–{LIVE})."),
        ("Methods", "Expected-win models (Pythagorean and regression), binomial tests, logistic regression checked "
                    f"with a look-back test (one season held out at a time), Monte Carlo simulation ({N_SIMS:,} runs), a gradient-boosted "
                    "win-probability model, nearest-neighbour matching and robustness checks."),
        ("How it was checked", f"Model settings are fitted on {FIT.start}–{FIT.stop - 1} only, so Denver's {SEASON} "
                               f"season is never used to fit the model that judges it. A test of the finding on "
                               f"{LIVE} was written down before the games it judges. A second script recomputes the "
                               "headline figures independently, and one command rebuilds every number, chart and "
                               f"this page. Two outside reviews led to a dated correction on {CORRECTION['date']} "
                               f"and tighter wording on {REVISION['date']}; a change to nflverse's models led to a "
                               f"second correction on {DATA_UPDATE['date']}."),
        ("Built with", "Python (pandas, NumPy, scikit-learn, matplotlib). Code written with Claude Code, an AI "
                       "coding assistant; I set the questions, the validation design and the tests, and checked "
                       "every result."),
    ]
    return ('<details class="brief" id="brief" open>'
            '<summary class="brief-h">For recruiters: the project in brief</summary><dl>'
            + "".join(f"<dt>{_h.escape(k)}</dt><dd>{_h.escape(v)}</dd>" for k, v in rows) + "</dl></details>")


def chart_html(name: str, alt: str, lazy: bool = True) -> str:
    """A chart that opens full size in an overlay (plain link without JS); phone version on narrow screens."""
    phone = name.replace(".png", "_phone.png")
    load = ' loading="lazy"' if lazy else ""
    head = (FIG / name).read_bytes()[16:24]   # width and height from the PNG header
    hw = int.from_bytes(head[4:], "big") / int.from_bytes(head[:4], "big")
    a = (f'href="img/{name}" data-full data-phone="img/{phone}" data-alt="{_h.escape(alt)}" '
         f'aria-label="Enlarge chart: {_h.escape(alt)}"')
    return (f'<figure style="--hw:{hw:.2f}"><a {a}><picture>'
            f'<source media="(max-width: 600px)" srcset="img/{phone}">'
            f'<img src="img/{name}" alt="{_h.escape(alt)}"{load}></picture></a>'
            f'<figcaption><a {a}>Enlarge chart</a></figcaption></figure>')


# Full-size chart overlay: closes on a tap outside the chart, the × button, Esc, or the browser back button
LIGHTBOX = """<dialog class="lightbox" id="lb" aria-label="Chart, full size">
<div class="lb-inner"><img alt=""></div>
<p class="lb-hint">Tap the chart to zoom in or out · tap outside to close</p>
<button type="button" class="lb-close" aria-label="Close">×</button>
</dialog>
<script>
(() => {
  const d = document.getElementById("lb");
  if (!d || typeof d.showModal !== "function") return;
  const img = d.querySelector("img");
  // Browsers with CloseWatcher (Chrome, Edge, Android) already close a modal dialog on Esc and the
  // back button; adding a history entry there would leave a stray one behind. Elsewhere, add one so
  // the back button closes the chart instead of leaving the page.
  const useHistory = !("CloseWatcher" in window);
  let pushed = false;
  const narrow = window.matchMedia("(max-width: 600px)");
  function open(src, alt) {
    img.classList.remove("zoom");
    img.src = src;
    img.alt = alt;
    d.showModal();
    d.querySelector(".lb-inner").scrollTop = 0;
    if (useHistory) { history.pushState({ lb: 1 }, ""); pushed = true; }
  }
  function dropHistoryEntry() {
    if (pushed) { pushed = false; if (history.state && history.state.lb) history.back(); }
  }
  function shut() { if (d.open) d.close(); dropHistoryEntry(); }
  d.addEventListener("close", dropHistoryEntry);  // Esc and other native closes
  window.addEventListener("popstate", () => { if (d.open) { pushed = false; d.close(); } });
  d.addEventListener("click", (e) => { if (e.target === img) img.classList.toggle("zoom"); else shut(); });
  document.querySelectorAll("a[data-full]").forEach((a) => a.addEventListener("click", (e) => {
    if (e.button || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    // On a phone, open the chart drawn for phones (larger text) rather than the wide desktop one
    open(narrow.matches && a.dataset.phone ? a.dataset.phone : a.href, a.dataset.alt || "");
  }));
  // Recruiter summary: open on wide screens, folded away on phones unless it was asked for
  const brief = document.getElementById("brief");
  if (brief) {
    const want = () => location.hash === "#brief";
    if (window.matchMedia("(max-width: 640px)").matches && !want()) brief.open = false;
    window.addEventListener("hashchange", () => { if (want()) brief.open = true; });
    document.querySelectorAll('a[href="#brief"]').forEach((a) => a.addEventListener("click", () => { brief.open = true; }));
  }
})();
</script>"""


def write_page(S, F, den, binom, method: str):
    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "img").mkdir(exist_ok=True)
    for f in FIG.glob("*.png"):
        shutil.copy(f, SITE / "img" / f.name)
    n_os, k_os = int(den.os_games), int(den.os_wins)
    tiles = [
        (f"{record(den.wins, int(den.games))}", "2025 regular-season record"),
        (f"{den.epa_wins:.1f}", "wins expected from efficiency"),
        (f"{den.pyth_wins:.1f}", "wins expected from points scored and allowed"),
        (f"{k_os}-{n_os - k_os}", "in one-score games (8 points or fewer)"),
    ]
    du_text, du_table, du_notes = data_update_md()
    quick = [("#games", f"Explore all {n_os} close games"), ("#brief", "Project summary for recruiters"),
             ("#corrections", f"Correction of {DATA_UPDATE['date']}")]
    parts = []
    for s in S:
        if s["id"] == "verdict":
            continue
        parts.append(f'<section id="{s["id"]}"><h2>{bold_md_to_html(s["title"])}</h2>')
        parts += [f"<p>{bold_md_to_html(p)}</p>" for p in s["paras"]]
        for im in (s.get("img"), s.get("img2")):
            if im:
                parts.append(chart_html(*im))
        if s.get("scorecard"):
            for conf, finding, evidence in s["table"].itertuples(index=False):
                cls = conf.split()[0].lower()
                parts.append(f'<div class="score {cls}"><span class="badge">{_h.escape(conf)}</span>'
                             f'<p class="finding">{_h.escape(finding)}</p><p>{_h.escape(evidence)}</p></div>')
        elif s.get("table") is not None:
            name = re.sub(r"^\d+\. ", "", re.sub(r"\*", "", s["title"]))
            tbl = html_table(s["table"].astype(str).map(_h.escape), label=f"Table: {name}")
            parts.append(tbl if len(s["table"]) <= 18 else f"<details><summary>Show the table</summary>{tbl}</details>")
        if s.get("table2"):
            parts.append(f"<p><strong>{_h.escape(s['table2'][0])}</strong></p>"
                         + html_table(s["table2"][1].astype(str).map(_h.escape), label=f"Table: {s['table2'][0]}"))
        parts.append("</section>")
    verdict = S[0]
    title = "Broncos 2025: Luck or Skill?"
    desc = _h.escape(F["verdict"])
    card = f"{PAGE_URL}img/7_verdict_card.png"
    card_alt = "Verdict: " + desc
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<meta name="author" content="{AUTHOR}">
<meta name="theme-color" content="#0b0f17">
<meta property="article:author" content="{AUTHOR}">
<link rel="canonical" href="{PAGE_URL}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Sports analytics portfolio">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{PAGE_URL}">
<meta property="og:image" content="{card}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{card_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{desc}">
<meta name="twitter:image" content="{card}">
<meta name="twitter:image:alt" content="{card_alt}">
<style>{PAGE_CSS}</style></head>
<body><main>
<p class="kicker">NFL data analysis · Python</p>
<h1>Broncos 2025: luck or skill?</h1>
<p class="lede">The 2025 Denver Broncos went {record(den.wins, int(den.games))} and won {k_os} of {n_os} games decided by
8 points or fewer. How much of that was repeatable team quality, how much was close-game execution, and what does it
say about their true level heading into {LIVE}?</p>
<p class="byline">By <strong>{AUTHOR}</strong> · Data: nflverse · {F['updated']} ·
<a href="{REPO_URL}/tree/main/broncos-luck-or-skill">Code and data on GitHub</a></p>
<div class="verdict">{bold_md_to_html(verdict['paras'][0])}</div>
<div class="tiles">{''.join(f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in tiles)}</div>
<p>{bold_md_to_html(verdict['paras'][1])}</p>
<p class="note live">{bold_md_to_html(live_callout(F))} <a href="#live">See section {SECTION_ORDER.index('live')}.</a></p>
<nav class="quick" aria-label="Shortcuts">{''.join(f'<a href="{h}">{_h.escape(t)}</a>' for h, t in quick)}</nav>
{recruiter_brief(F)}
<p class="note">{bold_md_to_html(correction_callout())} <a href="#corrections">See the corrections.</a></p>
<p class="note">{bold_md_to_html(verdict['paras'][2])}</p>
<nav class="toc" aria-label="Contents"><p class="toc-h">Contents</p><ul>{''.join(
    f'<li><a href="#{s["id"]}">{_h.escape(s["title"])}</a></li>' for s in S if s["id"] != "verdict")}
<li><a href="#method">Method, assumptions and limits</a></li>
<li><a href="#corrections">Corrections</a></li></ul></nav>
{''.join(parts)}
<section id="method">{md_block_to_html(method)}</section>
<section id="corrections">{md_block_to_html("### Corrections" + chr(10) + chr(10) + du_text)}
{html_table(du_table, label="Figures before and after the data-version correction")}
{md_block_to_html(du_notes)}
<p><strong>Original tables:</strong> every table and figure as published on {DATA_UPDATE['last_release']} is
<a href="{ORIGINALS_URL}">kept on GitHub</a>.</p>
{md_block_to_html(corrections_md())}</section>
<footer>Analysis by {AUTHOR}. Data: <a href="https://github.com/nflverse">nflverse</a> (schedules, play-by-play,
FTN charting) via the nflreadpy Python package. Deserve-to-win method and weights:
<a href="{METER['url']}">nfl_simulator</a> by dgrifka. Analysis, charts and page are reproduced by <code>analysis.py</code>.
<a href="{REPO_URL}/tree/main/broncos-luck-or-skill">Source on GitHub</a>.</footer>
</main>
{LIGHTBOX}
</body></html>
"""
    (SITE / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
