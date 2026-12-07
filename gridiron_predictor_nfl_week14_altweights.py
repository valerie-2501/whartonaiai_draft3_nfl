"""
GRIDIRON PREDICTOR - INLINE-STATS EDITION, ALTERNATIVE WEIGHTS (NFL 2026 Week 14)
=======================================================================
Everything you normally edit is pasted straight into this file - no CSVs, no API calls:

    SECTION 1  SETTINGS       home-field points, shrinkage, uncertainty, simulation size
    SECTION 2  TEAM STATS     one CSV row per team (paste / overwrite the numbers)
    SECTION 3  SLATE          the games to predict: (home, away, is_neutral, kickoff)

Run:   python gridiron_predictor_nfl_week14.py

DATA PROVENANCE (public, season-to-date, snapshot taken Dec 5-6 2026)
    Standings (W-L-T, PF, PA) ........ NFL.com standings
    Passer rating, yards, 3rd downs,
    scrimmage plays, rushing ......... NFL.com team stats (offense and defense tables)
    Fumbles lost ..................... CBS Sports team turnovers
    Fumble recoveries ................ NFL.com defense fumbles
    Snapshot = every game through Week 12, plus Thursday of Week 13 (KC at LA).
    It does NOT include the Week 13 Sunday/Monday games (Dec 6-7), so refresh the
    table after they finish for a better Week 14 forecast.

HOW EACH COLUMN WAS DERIVED (all per game unless stated)
    ppg / opp_ppg ................ points for / against  / games played
    passer_rating / opp_... ...... NFL.com team passer rating (offense) / passer rating allowed (defense)
    ypp / opp_ypp ................ (gross pass yds + rush yds) / scrimmage plays   (gross = before sack yards,
                                   used on both sides so offense and defense are comparable)
    rush_ypc / opp_rush_ypc ...... rushing yards per carry gained / allowed
    third_down_pct / opp_... ..... 3rd-down conversions / attempts, in percent
    turnovers_pg ................. (interceptions thrown + fumbles lost) / games      (giveaways)
    opp_turnovers_pg ............. (interceptions made + fumble recoveries) / games   (takeaways)
    plays_pg, sacks_*_pg ......... shown in the report; the rating model does not use them yet

KNOWN LIMITS: league fumble recoveries (197) exceed fumbles lost (191) by 3%, so takeaways are slightly
generous; PF/PA include defensive and special-teams touchdowns; ratings ignore injuries, weather and rest.
"""
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

# =====================================================================================================
# SECTION 1 - SETTINGS (edit freely)
# =====================================================================================================
WEEK_LABEL = "NFL 2026 - WEEK 14 (Dec 10-14) - ALTERNATIVE WEIGHTS"
HOME_FIELD_PTS = 2.0       # points added to the home team's margin (0 at neutral sites)
PRIOR_GAMES = 8.0          # shrinkage: rating weight = games / (games + PRIOR_GAMES); bigger = more regression
MARGIN_SD = 13.2           # std-dev of (actual margin - projected margin); calibrate from your own history
TOTAL_SD = 10.0            # std-dev of (actual total - projected total)
N_SIMS = 20000             # Monte-Carlo games per matchup
SEED = 7

# Model weights: + = higher is better for the team, - = lower is better. Only the RATIOS matter.
WEIGHTS = {   # ALTERNATIVE weights (analyst judgment, not fitted). Sum of |weights| = 2.00
    "ppg": +0.30, "opp_ppg": -0.30,                      # results: 30%
    "ypp": +0.30, "opp_ypp": -0.30,                      # pace-neutral efficiency: 30%
    "passer_rating": +0.26, "opp_passer_rating": -0.20,  # passing: 23%
    "rush_ypc": +0.08, "opp_rush_ypc": -0.06,            # rushing: 7%
    "third_down_pct": +0.05, "opp_third_down_pct": -0.05,  # 3rd down: 5%
    "turnovers_pg": -0.06, "opp_turnovers_pg": +0.04,    # turnovers: 5%
}

# =====================================================================================================
# SECTION 2 - TEAM STATS (paste or overwrite rows; keep the header line and one row per team)
# =====================================================================================================
TEAM_STATS_CSV = """
team,w,l,t,ppg,opp_ppg,passer_rating,opp_passer_rating,ypp,opp_ypp,rush_ypc,opp_rush_ypc,third_down_pct,opp_third_down_pct,turnovers_pg,opp_turnovers_pg,plays_pg,sacks_taken_pg,sacks_made_pg
Arizona Cardinals,3,9,0,17.33,29.17,78.80,107.40,4.71,5.61,4.05,4.06,37.28,43.62,1.33,0.92,65.33,2.67,1.92
Atlanta Falcons,3,8,0,19.55,26.00,72.00,99.40,5.54,5.58,4.85,4.39,34.81,40.28,2.09,0.91,61.64,2.00,2.00
Baltimore Ravens,4,8,0,22.08,26.67,90.80,97.40,5.68,5.35,4.59,3.72,36.55,37.65,1.42,0.83,62.33,2.25,2.50
Buffalo Bills,10,1,0,29.64,19.82,89.00,81.50,5.80,5.12,4.50,4.03,44.20,33.09,1.64,1.36,67.00,2.09,2.18
Carolina Panthers,6,5,0,26.55,26.27,94.40,86.00,5.75,5.48,4.41,4.90,36.62,46.21,1.27,1.64,67.18,3.09,2.09
Chicago Bears,9,2,0,27.36,21.09,90.90,90.30,5.60,6.10,4.36,4.98,45.45,27.27,1.82,1.55,71.55,2.36,3.00
Cincinnati Bengals,8,3,0,28.82,20.36,115.90,86.50,6.08,5.64,3.76,4.90,50.00,43.48,0.91,1.27,62.09,1.91,2.82
Cleveland Browns,6,5,0,18.27,21.45,91.70,86.70,5.27,5.17,3.80,4.37,35.14,37.25,1.18,1.27,64.45,4.09,3.00
Dallas Cowboys,5,7,0,31.25,29.25,101.60,106.90,5.72,6.19,4.12,5.09,46.41,46.31,1.00,0.75,68.08,1.50,2.67
Denver Broncos,8,3,0,21.91,21.55,79.00,85.00,4.62,5.35,3.64,4.55,33.09,41.98,1.00,1.27,62.00,1.36,2.91
Detroit Lions,8,3,0,29.36,23.55,106.40,96.00,6.25,5.47,4.84,4.19,40.91,44.97,0.73,0.91,67.09,2.09,3.64
Green Bay Packers,6,5,0,21.73,22.45,94.20,78.30,5.53,5.07,3.11,4.20,36.50,43.71,1.64,2.09,61.91,2.36,2.73
Houston Texans,5,6,0,25.91,22.27,103.20,89.00,5.56,5.35,3.64,3.85,40.82,35.42,0.55,0.91,66.00,2.36,3.18
Indianapolis Colts,3,9,0,20.08,27.58,65.20,103.40,4.67,6.01,4.28,4.73,33.77,33.10,1.75,0.75,64.50,2.33,2.25
Jacksonville Jaguars,8,3,0,29.45,17.00,104.40,82.40,5.89,5.25,3.99,3.85,43.70,32.59,0.82,1.55,63.00,1.64,1.91
Kansas City Chiefs,9,3,0,24.83,15.50,101.20,75.60,6.09,4.76,4.67,3.86,41.61,38.55,0.75,1.25,64.33,1.17,2.08
Las Vegas Raiders,5,7,0,24.25,28.33,95.80,102.50,5.12,6.04,3.05,4.75,42.24,44.22,1.17,1.50,63.58,2.33,2.17
Los Angeles Chargers,1,10,0,16.18,27.36,72.40,98.10,4.89,5.58,4.28,4.03,34.21,39.39,2.00,1.45,63.73,3.73,1.64
Los Angeles Rams,7,5,0,23.67,18.08,91.40,76.80,5.61,4.97,4.72,3.86,42.95,32.64,1.33,1.33,68.50,1.58,1.83
Miami Dolphins,1,10,0,15.36,24.82,72.50,102.90,4.88,5.44,4.23,3.79,34.53,43.88,1.27,1.09,59.55,3.09,1.64
Minnesota Vikings,8,3,0,19.45,15.91,82.00,73.80,4.82,5.10,3.98,4.26,36.05,32.62,1.09,1.91,61.27,2.55,3.73
New England Patriots,6,5,0,23.27,22.91,94.60,95.40,5.80,5.66,4.15,4.12,39.39,38.24,1.91,1.18,62.09,2.45,2.64
New Orleans Saints,3,8,0,20.36,25.09,86.10,97.50,4.86,5.53,3.72,4.29,42.77,45.21,1.82,1.00,68.27,2.82,2.73
New York Giants,7,3,1,23.64,22.18,86.70,83.10,5.22,5.22,3.93,4.58,36.67,37.59,1.45,1.45,67.18,3.00,1.82
New York Jets,4,8,0,20.33,24.17,100.90,99.10,5.48,5.26,4.05,4.35,36.42,39.73,0.83,1.17,62.00,2.92,2.83
Philadelphia Eagles,4,7,0,18.73,25.00,81.60,93.10,4.77,5.31,3.72,4.08,35.10,40.24,1.00,0.73,60.36,3.45,2.18
Pittsburgh Steelers,7,4,0,21.91,18.73,86.80,84.90,5.11,5.05,4.63,3.55,37.67,32.86,0.82,1.55,64.45,2.91,3.00
San Francisco 49ers,10,1,0,30.55,20.27,114.00,88.70,6.48,4.91,4.72,3.50,50.41,41.89,1.09,1.64,60.91,1.36,2.36
Seattle Seahawks,6,5,0,21.82,17.73,92.90,77.00,5.41,4.24,3.96,3.41,39.72,32.89,1.64,1.27,63.82,2.82,2.55
Tampa Bay Buccaneers,3,8,0,22.09,22.45,73.80,81.60,5.13,5.48,5.19,3.95,39.22,36.84,1.45,2.00,65.36,3.36,1.82
Tennessee Titans,1,10,0,19.73,29.73,86.10,104.00,5.10,5.97,4.37,4.14,34.62,43.85,1.27,1.09,60.00,2.00,2.00
Washington Commanders,5,5,1,22.27,23.64,92.40,92.80,5.24,5.39,4.28,3.93,33.56,39.46,0.73,1.82,65.09,2.27,2.00
"""

# =====================================================================================================
# SECTION 3 - SLATE: (home team, away team, is_neutral_site, kickoff label).  Names must match Section 2.
# =====================================================================================================
SLATE = [
    ("New England Patriots", "Minnesota Vikings", False, "Thu Dec 10  8:15 PM"),
    ("Cleveland Browns", "Atlanta Falcons", False, "Sun Dec 13  1:00 PM"),
    ("Detroit Lions", "Tennessee Titans", False, "Sun Dec 13  1:00 PM"),
    ("Miami Dolphins", "Chicago Bears", False, "Sun Dec 13  1:00 PM"),
    ("New York Jets", "Denver Broncos", False, "Sun Dec 13  1:00 PM"),
    ("Philadelphia Eagles", "Indianapolis Colts", False, "Sun Dec 13  1:00 PM"),
    ("Washington Commanders", "Houston Texans", False, "Sun Dec 13  1:00 PM"),
    ("Carolina Panthers", "New Orleans Saints", False, "Sun Dec 13  1:00 PM"),
    ("Baltimore Ravens", "Tampa Bay Buccaneers", False, "Sun Dec 13  1:00 PM"),
    ("Las Vegas Raiders", "Los Angeles Chargers", False, "Sun Dec 13  4:05 PM"),
    ("Cincinnati Bengals", "Kansas City Chiefs", False, "Sun Dec 13  4:25 PM"),
    ("San Francisco 49ers", "Los Angeles Rams", False, "Sun Dec 13  4:25 PM"),
    ("Seattle Seahawks", "New York Giants", False, "Sun Dec 13  4:25 PM"),
    ("Green Bay Packers", "Buffalo Bills", False, "Sun Dec 13  8:20 PM (SNF)"),
    ("Jacksonville Jaguars", "Pittsburgh Steelers", False, "Mon Dec 14  8:15 PM (MNF)"),
]

# =====================================================================================================
# SECTION 4 - MODEL (no need to edit below this line)
# =====================================================================================================
REPORT_ROWS = [  # label, column, format, higher_is_better (None = informational, not ranked)
    ("Points / game (PPG)", "ppg", "{:.1f}", True),
    ("Opp points / game (OPPG)", "opp_ppg", "{:.1f}", False),
    ("Point diff / game", "pd", "{:+.1f}", True),
    ("Passer rating (PSR)", "passer_rating", "{:.1f}", True),
    ("Opp passer rating (OPSR)", "opp_passer_rating", "{:.1f}", False),
    ("Yards / play (YPP)", "ypp", "{:.2f}", True),
    ("Opp yards / play (OYPP)", "opp_ypp", "{:.2f}", False),
    ("Rush yds / carry", "rush_ypc", "{:.2f}", True),
    ("Opp rush yds / carry", "opp_rush_ypc", "{:.2f}", False),
    ("3rd-down %", "third_down_pct", "{:.1f}", True),
    ("Opp 3rd-down %", "opp_third_down_pct", "{:.1f}", False),
    ("Giveaways / game", "turnovers_pg", "{:.2f}", False),
    ("Takeaways / game", "opp_turnovers_pg", "{:.2f}", True),
    ("Turnover margin / game", "tom", "{:+.2f}", True),
    ("Plays / game", "plays_pg", "{:.1f}", None),
    ("Sacks taken / game", "sacks_taken_pg", "{:.2f}", False),
    ("Sacks made / game", "sacks_made_pg", "{:.2f}", True),
    ("POWER RATING (pts vs avg)", "power", "{:+.1f}", True),
]


def load_stats(csv_text):
    df = pd.read_csv(io.StringIO(csv_text.strip()), skipinitialspace=True)
    if df["team"].duplicated().any():
        raise ValueError(f"Duplicate team rows: {df.loc[df['team'].duplicated(), 'team'].tolist()}")
    df["gp"] = df["w"] + df["l"] + df["t"]
    df = df.set_index("team")
    df["pd"] = df["ppg"] - df["opp_ppg"]
    df["tom"] = df["opp_turnovers_pg"] - df["turnovers_pg"]
    return df


def sanity_check(df):
    """In a closed league every point scored is a point allowed - catches typos and mixed snapshots."""
    pf, pa = (df["ppg"] * df["gp"]).sum(), (df["opp_ppg"] * df["gp"]).sum()
    ok = abs(pf - pa) / pf < 0.005
    print(f"[check] league points for {pf:.0f} vs against {pa:.0f} -> {'OK' if ok else 'MISMATCH - check your rows'}")
    missing = [c for c in WEIGHTS if c not in df.columns]
    if missing:
        print(f"[warn] rating built WITHOUT missing columns: {missing}")
    return ok


def rate_teams(df):
    """Opponent-agnostic power rating in points. Steps: z-score every stat across the league -> weighted composite
    -> convert composite to points by regressing on observed point differential -> shrink toward 0 by sample size."""
    use = {k: v for k, v in WEIGHTS.items() if k in df.columns}
    z = (df[list(use)] - df[list(use)].mean()) / df[list(use)].std(ddof=0).replace(0, 1.0)
    comp = sum(z[k] * w for k, w in use.items()) / sum(abs(w) for w in use.values())
    comp = comp - comp.mean()
    pdiff = df["pd"] - df["pd"].mean()
    slope = float((comp * pdiff).sum() / (comp ** 2).sum())          # points per composite unit
    rel = df["gp"] / (df["gp"] + PRIOR_GAMES)                         # reliability of a team's sample
    lg = (df["ppg"].mean() + df["opp_ppg"].mean()) / 2                # league points per team-game
    out = df.copy()
    out["composite"] = comp
    out["power"] = comp * slope * rel
    out["off_adj"] = (df["ppg"] - lg) * rel                           # points above avg this offense adds
    out["def_adj"] = (df["opp_ppg"] - lg) * rel                       # points above avg this defense allows
    out.attrs.update(lg=lg, slope=slope)
    return out


def project(rated, home, away, neutral=False):
    h, a = rated.loc[home], rated.loc[away]
    lg = rated.attrs["lg"]
    margin = h["power"] - a["power"] + (0.0 if neutral else HOME_FIELD_PTS)
    total = 2 * lg + h["off_adj"] + a["def_adj"] + a["off_adj"] + h["def_adj"]   # additive matchup form
    hp, ap = (total + margin) / 2, (total - margin) / 2
    rng = np.random.default_rng(SEED + len(home) + len(away))
    m = rng.normal(margin, MARGIN_SD, N_SIMS)
    t = rng.normal(total, TOTAL_SD, N_SIMS)
    return dict(home=home, away=away, margin=margin, total=total, home_pts=max(hp, 0), away_pts=max(ap, 0),
                p_home=norm.cdf(margin / MARGIN_SD), sim_p_home=(m > 0).mean(),
                m_lo=np.percentile(m, 10), m_hi=np.percentile(m, 90),
                t_lo=np.percentile(t, 10), t_hi=np.percentile(t, 90))


# =====================================================================================================
# SECTION 5 - REPORT
# =====================================================================================================
def nick(name):
    return name.split()[-1]


def book_spread(p):
    fav, dog_margin = (p["home"], p["margin"]) if p["margin"] >= 0 else (p["away"], -p["margin"])
    return f"{nick(fav)} -{dog_margin:.1f}"


def rank_of(rated, col, team, higher_is_better):
    return int((rated[col] > rated.loc[team, col]).sum() + 1) if higher_is_better else \
        int((rated[col] < rated.loc[team, col]).sum() + 1)


def team_cell(rated, team, col, fmt, hib):
    v = fmt.format(rated.loc[team, col])
    return f"{v} (#{rank_of(rated, col, team, hib)})" if hib is not None else v


def print_summary(preds, slate):
    print(f"\n{WEEK_LABEL} - PROJECTIONS")
    print("=" * 132)
    print(f"{'Kickoff (ET)':<30}{'Away':<24}{'Home':<26}{'Projected score':<30}{'Spread':<18}{'Total':>6}  {'Home win':>8}")
    print("-" * 132)
    for p, (_, _, _, ko) in zip(preds, slate):
        score = f"{nick(p['away'])} {p['away_pts']:.1f} - {nick(p['home'])} {p['home_pts']:.1f}"
        print(f"{ko:<30}{p['away']:<24}{p['home']:<26}{score:<30}{book_spread(p):<18}{p['total']:>6.1f}  {p['p_home'] * 100:>7.1f}%")
    print("=" * 132)


def print_matchup(rated, p, ko, neutral):
    a, h = p["away"], p["home"]
    print(f"\n{'#' * 118}\n{ko}  |  {a}  @  {h}{'  (neutral site)' if neutral else ''}\n{'#' * 118}")
    print(f"{'':<30}{'AWAY: ' + a:<44}{'HOME: ' + h:<44}")
    rec = lambda t: f"{rated.loc[t, 'w']}-{rated.loc[t, 'l']}-{rated.loc[t, 't']}  ({rated.loc[t, 'gp']} games)"
    print(f"{'Record':<30}{rec(a):<44}{rec(h):<44}")
    for label, col, fmt, hib in REPORT_ROWS:
        print(f"{label:<30}{team_cell(rated, a, col, fmt, hib):<44}{team_cell(rated, h, col, fmt, hib):<44}")
    print("-" * 118)
    print(f"Projected final : {a} {p['away_pts']:.1f}  -  {h} {p['home_pts']:.1f}")
    print(f"Spread          : {book_spread(p)}   (home margin {p['margin']:+.1f}; 80% range {p['m_lo']:+.1f} to {p['m_hi']:+.1f})")
    print(f"Total           : {p['total']:.1f}   (80% range {p['t_lo']:.1f} to {p['t_hi']:.1f})")
    print(f"Win probability : {h} {p['p_home'] * 100:.1f}%  |  {a} {(1 - p['p_home']) * 100:.1f}%   "
          f"(simulation: {p['sim_p_home'] * 100:.1f}% home)")


def main():
    stats = load_stats(TEAM_STATS_CSV)
    sanity_check(stats)
    unknown = sorted({t for g in SLATE for t in g[:2]} - set(stats.index))
    if unknown:
        sys.exit(f"[error] team names in SLATE not found in TEAM_STATS_CSV: {unknown}")
    rated = rate_teams(stats)
    print(f"[info] {len(rated)} teams | league avg {rated.attrs['lg']:.2f} pts/team-game | "
          f"composite->points slope {rated.attrs['slope']:.2f} | prior games {PRIOR_GAMES:.0f}")
    preds = [project(rated, h, a, n) for h, a, n, _ in SLATE]
    print_summary(preds, SLATE)
    for p, (_, _, n, ko) in zip(preds, SLATE):
        print_matchup(rated, p, ko, n)


if __name__ == "__main__":
    main()
