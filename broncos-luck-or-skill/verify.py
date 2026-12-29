"""Independent check of the headline numbers.

Recomputes the main figures straight from the cached nflverse files, without importing or
reusing anything from analysis.py, and compares them with outputs/findings.json. If the two
ever disagree, one of them has a bug.

    python analysis.py     # first, so data/raw/ and outputs/ exist
    python verify.py       # exits with an error if any figure doesn't match
"""

from __future__ import annotations

import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}   # relocated teams keep one code
rows = []


def check(name: str, got, want, tol: float = 0.0):
    ok = abs(float(got) - float(want)) <= tol
    rows.append((name, got, want, "ok" if ok else "MISMATCH"))


def tail(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


F = json.loads((OUT / "findings.json").read_text())
den_f = F["denver_2025"]

# ---- Scores: one row per team per regular-season game
s = pd.read_parquet(RAW / "schedules.parquet")
s = s[s.home_score.notna()].copy()
for c in ("home_team", "away_team"):
    s[c] = s[c].replace(MOVED)
reg = s[s.game_type == "REG"]
home = reg.rename(columns={"home_team": "team", "home_score": "pf", "away_score": "pa"})
away = reg.rename(columns={"away_team": "team", "away_score": "pf", "home_score": "pa"})
g = pd.concat([home, away])[["game_id", "season", "week", "team", "pf", "pa"]]
g["w"] = (g.pf > g.pa) + 0.5 * (g.pf == g.pa)
g["close"] = (g.pf - g.pa).abs() <= 8

d25 = g[(g.team == "DEN") & (g.season == 2025)]
pf, pa = d25.pf.sum(), d25.pa.sum()
check("2025 wins", d25.w.sum(), den_f["wins"])
check("2025 one-score wins", d25[d25.close].w.sum(), den_f["os_wins"])
check("2025 one-score games", d25.close.sum(), den_f["os_games"])
check("2025 point differential", pf - pa, den_f["pf"] - den_f["pa"])
check("Pythagorean wins", 17 * pf ** 2.37 / (pf ** 2.37 + pa ** 2.37), den_f["pyth_wins"], 0.005)

# ---- Do close-game records repeat?
ts = g.groupby(["team", "season"]).agg(G=("w", "size"), W=("w", "sum")).reset_index()
cl = g[g.close].groupby(["team", "season"]).agg(cg=("w", "size"), cw=("w", "sum")).reset_index()
ts = ts.merge(cl, how="left").fillna(0)
ts["cp"] = ts.cw / ts.cg.replace(0, np.nan)
pr = ts.merge(ts.assign(season=ts.season - 1), on=["team", "season"], suffixes=("", "_n"))
pr = pr[pr.season.between(2002, 2024)].dropna(subset=["cp", "cp_n"])
big = pr[pr.cw >= 9]
check("pairs of consecutive seasons", len(pr), F["history"]["n_pairs_os"])
check("year-to-year r, one-score win %", np.corrcoef(pr.cp, pr.cp_n)[0, 1], F["history"]["r_os"], 0.0005)
check("teams with 9+ one-score wins", len(big), F["history"]["n_big"])
check("their next-year one-score win %", big.cw_n.sum() / big.cg_n.sum(), F["history"]["big_os_pct_next"], 0.0005)
check("P(11+ of 13), coin flip", tail(11, 13, 0.5), F["binomial"]["coin"], 1e-6)

# ---- Efficiency: net EPA per play from play-by-play, then expected wins
pb = pd.concat([pd.read_parquet(RAW / f"pbp_{y}.parquet") for y in range(2010, 2027)], ignore_index=True)
for c in ("home_team", "away_team", "posteam", "defteam"):
    pb[c] = pb[c].replace(MOVED)
r = pb[(pb.season_type == "REG") & ((pb["pass"] == 1) | (pb["rush"] == 1)) & pb.epa.notna()]
off = r.groupby(["season", "posteam"]).epa.mean()
dfn = r.groupby(["season", "defteam"]).epa.mean().rename_axis(["season", "posteam"])
net = (off - dfn).rename("net").reset_index().rename(columns={"posteam": "team"})
m = ts.merge(net, on=["team", "season"])
fit = m[m.season.between(2010, 2024)]
slope, icpt = np.polyfit(fit.net, fit.W / fit.G, 1)
den = m[(m.team == "DEN") & (m.season == 2025)].iloc[0]
check("Denver net EPA per play", den.net, den_f["net_epa"], 1e-6)
check("Denver efficiency rank", (m[m.season == 2025].net > den.net).sum() + 1, F["net_epa_rank"])
check("expected wins from efficiency", 17 * (icpt + slope * den.net), den_f["epa_wins"], 0.005)
check("R-squared of that model", np.corrcoef(fit.net, fit.W / fit.G)[0, 1] ** 2, F["models"]["epa_win_model"]["r2"], 0.0005)
fo = fit[fit.cg > 0]
s2, i2 = np.polyfit(fo.net, fo.cp, 1, w=np.sqrt(fo.cg))
p_close = i2 + s2 * den.net
check("expected one-score win rate", p_close, F["binomial"]["p_hat"], 0.0005)
check("P(11+ of 13) at that rate", tail(11, 13, p_close), F["binomial"]["expected"], 0.0005)

# ---- One-score games are counted once per game, not once per team
cl_fit = g[g.close & g.season.between(2010, 2024)]
check("one-score games 2010-24, each counted once", cl_fit.game_id.nunique(), F["models"]["epa_os_model"]["games"])
check("the same games as team appearances (double)", len(cl_fit), F["models"]["epa_os_model"]["team_games"])

# ---- Close-game model A, rebuilt here: home +1, away -1, neutral 0, no separate intercept
from sklearn.linear_model import LogisticRegression  # noqa: E402

site = np.where(reg.location == "Neutral", 0.0, 1.0)
hm = pd.DataFrame({"game_id": reg.game_id, "season": reg.season, "team": reg.home_team, "opp": reg.away_team,
                   "site": site, "margin": reg.home_score - reg.away_score, "listed_home": True})
aw = hm.assign(team=hm.opp, opp=hm.team, site=-hm.site, margin=-hm.margin, listed_home=False)
sides = pd.concat([hm, aw], ignore_index=True)
sides = sides.merge(net, on=["team", "season"]).merge(
    net.rename(columns={"team": "opp", "net": "opp_net"}), on=["opp", "season"])
sides["d_net"] = sides.net - sides.opp_net
sides = sides[sides.margin.abs().between(1, 8)]           # one-score games, no ties
train = sides[sides.season.between(2011, 2024) & sides.listed_home]   # one row per game
model_a = LogisticRegression(C=1e6, max_iter=1000, fit_intercept=False).fit(
    train[["site", "d_net"]], (train.margin > 0).astype(int))
d_games = sides[(sides.season == 2025) & ((sides.team == "DEN") | (sides.opp == "DEN"))].copy()
d_games["p"] = model_a.predict_proba(d_games[["site", "d_net"]])[:, 1]
cg_f = F["close_game_models"]
check("close-game model A: games fitted on", len(train), cg_f["n_games"])
check("close-game model A: Denver's expected close wins", d_games[d_games.team == "DEN"].p.sum(),
      cg_f["A"]["den_exp_wins"], 0.005)
check("home/away symmetry: worst gap from 100% in a game", (d_games.groupby("game_id").p.sum() - 1).abs().max(),
      0.0, 1e-9)
check("home/away symmetry reported by analysis.py", max(cg_f[k]["max_symmetry_gap"] for k in "ABC"), 0.0, 1e-9)

# ---- Model A with every game removed from its own efficiency inputs, then refitted
per = []
for col, lab in (("posteam", "off"), ("defteam", "def")):
    x = r.groupby(["game_id", "season", col]).epa.agg(["sum", "size"]).reset_index()
    x.columns = ["game_id", "season", "team", f"{lab}_s", f"{lab}_n"]
    per.append(x)
pgm = per[0].merge(per[1], on=["game_id", "season", "team"])
tot = pgm.groupby(["season", "team"])[["off_s", "off_n", "def_s", "def_n"]].transform("sum")
pgm["net_x"] = ((tot.off_s - pgm.off_s) / (tot.off_n - pgm.off_n)
                - (tot.def_s - pgm.def_s) / (tot.def_n - pgm.def_n))
left = sides.merge(pgm[["game_id", "team", "net_x"]], on=["game_id", "team"]).merge(
    pgm[["game_id", "team", "net_x"]].rename(columns={"team": "opp", "net_x": "opp_x"}), on=["game_id", "opp"])
left["d_x"] = left.net_x - left.opp_x
tr_x = left[left.season.between(2011, 2024) & left.listed_home]
model_x = LogisticRegression(C=1e6, max_iter=1000, fit_intercept=False).fit(
    tr_x[["site", "d_x"]], (tr_x.margin > 0).astype(int))
den_x = left[(left.season == 2025) & (left.team == "DEN")]
check("model A, each game removed from its own inputs", model_x.predict_proba(den_x[["site", "d_x"]])[:, 1].sum(),
      F["model_a_leave_out"]["all_removed_refit"], 0.005)

# ---- Late-game EPA of the winning side in one-score wins (turnovers, kicks and special teams left out)
lp = pb[(pb.season_type == "REG") & (pb.qtr >= 4) & pb.epa.notna() & pb.posteam.notna()]
lp = lp[~((lp.special_teams_play == 1) | lp.play_type.isin(["field_goal", "extra_point", "punt", "kickoff"])
          | (lp.interception == 1) | (lp.fumble_lost == 1))]
cw = reg[(reg.home_score - reg.away_score).abs().between(1, 8) & reg.season.between(2010, 2025)].copy()
cw["winner"] = np.where(cw.home_score > cw.away_score, cw.home_team, cw.away_team)
lp = lp[["game_id", "posteam", "epa"]].merge(cw[["game_id", "winner"]], on="game_id")
lp["w"] = np.where(lp.posteam == lp.winner, lp.epa, -lp.epa)
cw = cw.merge(lp.groupby("game_id").w.sum().rename("late").reset_index(), on="game_id", how="left")
cw["late"] = cw.late.fillna(0.0)
lb = F["late_game_benchmark"]
check("late EPA per one-score win, league 2010-24", cw[cw.season <= 2024].late.mean(), lb["league_mean"], 0.005)
check("late EPA per one-score win, Denver 2025", cw[(cw.season == 2025) & (cw.winner == "DEN")].late.mean(),
      lb["den_mean"], 0.005)

# ---- The data on disk is the data this release was built from
man = json.loads((ROOT / F["data_manifest"]["file"]).read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


check("input files that differ from the release manifest",
      sum(not (RAW / f["file"]).exists() or sha256(RAW / f["file"]) != f["sha256"] for f in man["files"]), 0)
check("input files whose row count differs from the manifest",
      sum(not (RAW / f["file"]).exists() or len(pd.read_parquet(RAW / f["file"], columns=[])) != f["rows"]
          for f in man["files"]), 0)
# Every file the analysis reads: schedules, play-by-play and deserve-to-win plays per season, FTN charting,
# and the 2025 injury report. None may be missing from the manifest.
needed = ({"schedules.parquet", "injuries_2025.parquet", "meter_2025.parquet", "meter_2026.parquet"}
          | {f"pbp_{y}.parquet" for y in range(2010, 2027)} | {f"ftn_{y}.parquet" for y in range(2022, 2027)})
check("inputs the analysis reads that the manifest leaves out", len(needed - {f["file"] for f in man["files"]}), 0)

# nflverse rebuilt its models in December 2026: the play-by-play and deserve-to-win files of a season must be on the
# same version, or their EPA differs on almost every play.
gap = 0
for y in (2025, 2026):
    e1, e2 = (pd.read_parquet(RAW / f"{k}_{y}.parquet", columns=["epa"]).epa for k in ("pbp", "meter"))
    gap += int((e1 - e2).abs().gt(1e-6).sum()) if len(e1) == len(e2) else 10 ** 6
check("plays whose EPA differs between a season's two files", gap, 0)

# ---- Rolling forecasts: each season predicted from earlier seasons only
gaps = []
for y in range(2015, 2026):
    tr, te = m[m.season.between(2010, y - 1)], m[m.season == y]
    b, a = np.polyfit(tr.net, tr.W / tr.G, 1)
    gap = te.W - (a + b * te.net) * te.G
    if y < 2025:
        gaps.append(gap)
    else:
        den_gap = float(gap[te.team == "DEN"].iloc[0])
gaps = pd.concat(gaps)
check("share of teams beating forecast by as much", (gaps >= den_gap).mean(), F["robustness"]["rolling"]["share_gap_ge"], 0.0005)

# ---- Comebacks, from the running score columns (analysis.py uses the score-difference column)
late = pb[(pb.qtr >= 4) & pb.posteam.notna() & pb.posteam_score.notna()]


def most_behind(game_id: str) -> int:
    p = late[late.game_id == game_id]
    den_pts = np.where(p.posteam == "DEN", p.posteam_score, p.defteam_score)
    opp_pts = np.where(p.posteam == "DEN", p.defteam_score, p.posteam_score)
    return int(max(0, (opp_pts - den_pts).max()))


wins25 = d25[d25.close & (d25.w == 1)]
mine = {gid: most_behind(gid) for gid in wins25.game_id}
theirs = pd.read_csv(OUT / "close_games_2025.csv").set_index("game_id").q4_max_deficit
check("close wins where Denver trailed in Q4/OT", sum(v > 0 for v in mine.values()),
      int((theirs.loc[list(mine)] > 0).sum()))
check("largest Q4 deficit overcome", max(mine.values()), int(theirs.loc[list(mine)].max()))

lg = late[(late.season_type == "REG") & late.season.between(2010, 2024)]
h_pts = np.where(lg.posteam == lg.home_team, lg.posteam_score, lg.defteam_score)
a_pts = np.where(lg.posteam == lg.home_team, lg.defteam_score, lg.posteam_score)
span = pd.DataFrame({"game_id": lg.game_id.values, "hd": h_pts - a_pts}).groupby("game_id").hd.agg(["min", "max"])
cg = reg[reg.season.between(2010, 2024) & ((reg.home_score - reg.away_score).abs() <= 8)
         & (reg.home_score != reg.away_score)].merge(span, left_on="game_id", right_index=True)
trailed = np.where(cg.home_score > cg.away_score, cg["min"] < 0, cg["max"] > 0)
check("league: one-score wins counted", len(cg), F["comeback_baseline"]["n_wins"])
check("league: winner trailed in Q4/OT", trailed.mean(), F["comeback_baseline"]["share_trailed_q4"], 0.0005)

# ---- 2026 so far
d26 = g[(g.team == "DEN") & (g.season == 2026)]
live = next(x for x in F["denver_by_season"] if x["season"] == 2026)
check("2026 wins so far", d26.w.sum(), live["wins"])
check("2026 one-score wins so far", d26[d26.close].w.sum(), live["os_wins"])
check("2026 one-score games so far", d26.close.sum(), live["os_games"])

out = pd.DataFrame(rows, columns=["Figure", "Recomputed here", "analysis.py", "Result"])
out["Recomputed here"] = out["Recomputed here"].map(lambda v: f"{float(v):.4g}")
out["analysis.py"] = out["analysis.py"].map(lambda v: f"{float(v):.4g}")
print(out.to_string(index=False))
bad = int((out.Result != "ok").sum())
print(f"\n{len(out) - bad} of {len(out)} figures match." + ("" if not bad else f" {bad} DO NOT MATCH."))
sys.exit(1 if bad else 0)
