import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


class GridironMatchPredictor:
    """
    League-agnostic American football prediction engine.
    Works with college, UFL, CFL, European, or fictional gridiron box-score data.
    """

    def __init__(self, ewma_span=6, pyth_exp=2.37, srs_alpha=10.0):
        self.ewma_span = ewma_span
        self.pyth_exp = pyth_exp
        self.srs_alpha = srs_alpha
        self.model_ridge_ = None
        self.model_xgb_ = None
        self.feature_cols_ = []
        self.margin_std_ = 14.0
        self.league_avg_total_ = 45.0

    def _compute_srs_adjustments(self, past_games, stat_col):
        """
        Solve an opponent-adjusted Ridge system (generic DVOA / SRS) for any stat
        using strictly historical games prior to the target round.
        """
        teams = sorted(set(past_games['team_a']).union(set(past_games['team_b'])))
        team_idx = {t: i for i, t in enumerate(teams)}
        n_teams = len(teams)
        n_games = len(past_games)

        if n_games < 6 or n_teams < 3:
            return {t: 0.0 for t in teams}, {t: 0.0 for t in teams}

        # Design matrix: [Offense_i (n_teams) | Defense_j (n_teams)]
        # Each game yields two observations: Team A off vs Team B def, and Team B off vs Team A def
        X = np.zeros((2 * n_games, 2 * n_teams))
        y = np.zeros(2 * n_games)

        a_idx = past_games['team_a'].map(team_idx).values
        b_idx = past_games['team_b'].map(team_idx).values
        val_a = past_games[f'{stat_col}_a'].values
        val_b = past_games[f'{stat_col}_b'].values
        league_mean = np.nanmean(np.concatenate([val_a, val_b]))

        for g in range(n_games):
            # Team A offense vs Team B defense
            X[2 * g, a_idx[g]] = 1.0
            X[2 * g, n_teams + b_idx[g]] = 1.0
            y[2 * g] = val_a[g] - league_mean

            # Team B offense vs Team A defense
            X[2 * g + 1, b_idx[g]] = 1.0
            X[2 * g + 1, n_teams + a_idx[g]] = 1.0
            y[2 * g + 1] = val_b[g] - league_mean

        # Closed-form Ridge solution: (X^T X + alpha * I)^-1 X^T y
        reg = self.srs_alpha * np.eye(2 * n_teams)
        ratings = np.linalg.solve(X.T @ X + reg, X.T @ y)

        off_srs = {teams[i]: ratings[i] for i in range(n_teams)}
        def_srs = {teams[i]: ratings[n_teams + i] for i in range(n_teams)}  # Lower = stronger defense
        return off_srs, def_srs

    def _engineer_game_features(self, df):
        """Transform raw game box scores into leakage-free gridiron matchup features."""
        df = df.sort_values('round_idx').reset_index(drop=True).copy()
        df['margin'] = df['pts_a'] - df['pts_b']
        df['total_pts'] = df['pts_a'] + df['pts_b']
        if 'is_neutral' not in df.columns:
            df['is_neutral'] = 0

        # Derive Points Per Play if play counts are supplied
        if 'plays_a' in df.columns and 'plays_b' in df.columns:
            df['ppp_a'] = df['pts_a'] / df['plays_a'].clip(lower=1)
            df['ppp_b'] = df['pts_b'] / df['plays_b'].clip(lower=1)

        # Identify all paired box-score metrics automatically
        excluded = {'team_a', 'team_b'}
        base_stats = sorted(list(
            {c[:-2] for c in df.columns if c.endswith('_a') and c not in excluded}
            .intersection({c[:-2] for c in df.columns if c.endswith('_b') and c not in excluded})
        ))

        # Build team-level game logs (mirroring opponent offense as team defense)
        side_a = df[['match_id', 'round_idx', 'team_a', 'team_b'] + [f'{s}_a' for s in base_stats] + [f'{s}_b' for s in base_stats]].copy()
        side_a.columns = ['match_id', 'round_idx', 'team', 'opp'] + [f'off_{s}' for s in base_stats] + [f'def_{s}' for s in base_stats]

        side_b = df[['match_id', 'round_idx', 'team_b', 'team_a'] + [f'{s}_b' for s in base_stats] + [f'{s}_a' for s in base_stats]].copy()
        side_b.columns = ['match_id', 'round_idx', 'team', 'opp'] + [f'off_{s}' for s in base_stats] + [f'def_{s}' for s in base_stats]

        logs = pd.concat([side_a, side_b], ignore_index=True).sort_values(['team', 'round_idx'])

        roll_cols = []
        for s in base_stats:
            for side in ['off', 'def']:
                col = f'{side}_{s}'
                r_col = f'roll_{col}'
                # Strict shift(1) guarantees zero leakage from current game
                logs[r_col] = (
                    logs.groupby('team')[col]
                    .transform(lambda x: x.shift(1).ewm(span=self.ewma_span, min_periods=1).mean())
                )
                # Fill Week 1 priors with round league mean
                logs[r_col] = logs[r_col].fillna(logs.groupby('round_idx')[r_col].transform('mean')).fillna(0.0)
                roll_cols.append(r_col)

        # Compute Football Pythagorean Expectation from rolling PF and PA
        pf = logs['roll_off_pts'].clip(lower=1.0)
        pa = logs['roll_def_pts'].clip(lower=1.0)
        logs['roll_pyth'] = (pf ** self.pyth_exp) / ((pf ** self.pyth_exp) + (pa ** self.pyth_exp))
        roll_cols.append('roll_pyth')

        # Merge rolling stats back to match level
        merged = (
            df.merge(logs[['match_id', 'team'] + roll_cols], left_on=['match_id', 'team_a'], right_on=['match_id', 'team'])
            .rename(columns={c: f'a_{c}' for c in roll_cols})
            .drop(columns=['team'])
            .merge(logs[['match_id', 'team'] + roll_cols], left_on=['match_id', 'team_b'], right_on=['match_id', 'team'])
            .rename(columns={c: f'b_{c}' for c in roll_cols})
            .drop(columns=['team'])
        )

        # Compute expanding-window Opponent-Adjusted (SRS) ratings per round for key metrics
        srs_targets = [s for s in ['pts', 'ypp', 'passer_rating'] if s in base_stats]
        for s in srs_targets:
            merged[f'srs_net_{s}'] = 0.0

        for r in sorted(merged['round_idx'].unique()):
            past = df[df['round_idx'] < r]
            idx_r = merged['round_idx'] == r
            for s in srs_targets:
                off_srs, def_srs = self._compute_srs_adjustments(past, s)
                a_off = merged.loc[idx_r, 'team_a'].map(off_srs).fillna(0.0)
                b_def = merged.loc[idx_r, 'team_b'].map(def_srs).fillna(0.0)
                b_off = merged.loc[idx_r, 'team_b'].map(off_srs).fillna(0.0)
                a_def = merged.loc[idx_r, 'team_a'].map(def_srs).fillna(0.0)
                # Net opponent-adjusted matchup edge
                merged.loc[idx_r, f'srs_net_{s}'] = (a_off + b_def) - (b_off + a_def)

        # Construct final football matchup differentials
        X_cols = ['home_adv', 'diff_pyth']
        merged['home_adv'] = np.where(merged['is_neutral'] == 1, 0.0, 1.0)
        merged['diff_pyth'] = merged['a_roll_pyth'] - merged['b_roll_pyth']

        for s in base_stats:
            net_col = f'net_{s}'
            if 'turnover' in s:
                # For turnovers, lower is better: (B turnovers - A turnovers)
                merged[net_col] = (
                    (merged[f'b_roll_off_{s}'] - merged[f'a_roll_def_{s}']) -
                    (merged[f'a_roll_off_{s}'] - merged[f'b_roll_def_{s}'])
                )
            else:
                # Standard offensive-vs-defensive matchup edge
                merged[net_col] = (
                    (merged[f'a_roll_off_{s}'] - merged[f'b_roll_def_{s}']) -
                    (merged[f'b_roll_off_{s}'] - merged[f'a_roll_def_{s}'])
                )
            X_cols.append(net_col)

        for s in srs_targets:
            X_cols.append(f'srs_net_{s}')

        self.feature_cols_ = X_cols
        return merged

    def fit_and_evaluate(self, games_df, start_round=4):
        """
        Train and evaluate via walk-forward validation on any gridiron game log,
        leaving final models fitted on all completed games for future predictions.
        """
        data = self._engineer_game_features(games_df)
        preds = []

        for r in sorted(data['round_idx'].unique()):
            if r < start_round:
                continue
            train = data[data['round_idx'] < r]
            test = data[data['round_idx'] == r]
            if len(train) < 15 or len(test) == 0:
                continue

            margin_std = max(train['margin'].std(), 1.0)
            X_tr, y_tr_z = train[self.feature_cols_].copy(), train['margin'] / margin_std
            X_te = test[self.feature_cols_].copy()

            # Neutral-site antisymmetry augmentation
            neutral = train['is_neutral'] == 1
            if neutral.any():
                X_tr = pd.concat([X_tr, -X_tr[neutral]], ignore_index=True)
                y_tr_z = pd.concat([y_tr_z, -y_tr_z[neutral]], ignore_index=True)

            ridge = make_pipeline(
                StandardScaler(with_mean=False),
                RidgeCV(alphas=np.logspace(0, 3, 25), fit_intercept=False)
            )
            ridge.fit(X_tr, y_tr_z)

            xgb = XGBRegressor(
                n_estimators=100, max_depth=2, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=20.0, random_state=42
            )
            xgb.fit(X_tr, y_tr_z)

            pred_z = 0.65 * ridge.predict(X_te) + 0.35 * xgb.predict(X_te)
            fold_out = test[['match_id', 'round_idx', 'team_a', 'team_b', 'margin']].copy()
            fold_out['pred_spread'] = pred_z * margin_std
            fold_out['win_prob_a'] = norm.cdf(pred_z)
            preds.append(fold_out)

        # Fit final production models on all available games
        self.margin_std_ = max(data['margin'].std(), 1.0)
        self.league_avg_total_ = data['total_pts'].mean()
        X_all = data[self.feature_cols_]
        y_all_z = data['margin'] / self.margin_std_

        self.model_ridge_ = make_pipeline(
            StandardScaler(with_mean=False),
            RidgeCV(alphas=np.logspace(0, 3, 25), fit_intercept=False)
        ).fit(X_all, y_all_z)

        self.model_xgb_ = XGBRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=20.0, random_state=42
        ).fit(X_all, y_all_z)

        res = pd.concat(preds, ignore_index=True)
        decided = res[res['margin'] != 0]
        print(f"Walk-Forward MAE: {mean_absolute_error(res['margin'], res['pred_spread']):.2f} pts")
        print(f"Winner Accuracy:  {np.mean((decided['pred_spread'] > 0) == (decided['margin'] > 0)) * 100:.1f}%")
        print(f"Brier Score:      {brier_score_loss((decided['margin'] > 0).astype(int), decided['win_prob_a']):.4f}")
        return res

    def predict_from_team_table(self, team_stats_df, matchups, home_field_pts=2.5):
        """
        Generate predictions directly from a table of current team statistics
        (e.g., PPG, Opp PPG, Passer Rating, Opp Passer Rating, YPP, Opp YPP, Turnovers/G)
        for any real non-NFL or fictional league.
        """
        df = team_stats_df.set_index('team').copy()

        # Z-score normalize every numeric column across the league table
        z_df = (df - df.mean()) / df.std(ddof=0).replace(0, 1.0)

        # Football domain weights (used when predicting directly from summary tables)
        # Positive weight = higher value helps team; Negative weight = higher value hurts team
        domain_weights = {
            'ppg': 0.28,
            'opp_ppg': -0.28,
            'passer_rating': 0.24,
            'opp_passer_rating': -0.22,
            'ypp': 0.20,
            'opp_ypp': -0.20,
            'rush_ypc': 0.10,
            'opp_rush_ypc': -0.10,
            'third_down_pct': 0.12,
            'opp_third_down_pct': -0.12,
            'turnovers_pg': -0.14,
            'opp_turnovers_pg': 0.14,
        }

        available = [c for c in domain_weights if c in z_df.columns]
        # Composite power rating in standard deviation units
        power_z = sum(z_df[c] * domain_weights[c] for c in available)
        # Rescale composite power rating so 1.0 unit ≈ 7.0 points of spread
        power_pts = (power_z / max(power_z.std(), 1e-5)) * 7.0

        league_std = max(df['ppg'].std() * 2.1, 12.5) if 'ppg' in df.columns else 13.5
        predictions = []

        for home_team, away_team, is_neutral in matchups:
            hfa = 0.0 if is_neutral else home_field_pts
            pred_margin = (power_pts[home_team] - power_pts[away_team]) + hfa
            win_prob = norm.cdf(pred_margin / league_std)

            # Project individual team scores from offensive PPG vs opponent defensive PPG
            if 'ppg' in df.columns and 'opp_ppg' in df.columns:
                lg_ppg = df['ppg'].mean()
                exp_total = (
                    (df.loc[home_team, 'ppg'] + df.loc[away_team, 'opp_ppg']) / 2.0 +
                    (df.loc[away_team, 'ppg'] + df.loc[home_team, 'opp_ppg']) / 2.0
                )
                # Blend expected total gently toward league average
                exp_total = 0.75 * exp_total + 0.25 * (2 * lg_ppg)
            else:
                exp_total = self.league_avg_total_

            proj_home = max(0.0, (exp_total + pred_margin) / 2.0)
            proj_away = max(0.0, (exp_total - pred_margin) / 2.0)

            predictions.append({
                'Home/Team A': home_team,
                'Away/Team B': away_team,
                'Projected Score': f"{proj_home:.1f} - {proj_away:.1f}",
                'Predicted Spread (A)': round(pred_margin, 1),
                'Win Prob (A)': f"{win_prob * 100:.1f}%",
                'Total Score': f"{(proj_home + proj_away):.1f}",
            })

        return pd.DataFrame(predictions)


# =====================================================================
# DEMONSTRATION: FICTIONAL "CONTINENTAL GRIDIRON LEAGUE" (CGL)
# =====================================================================
# 1. Enter season-to-date team box-score stats for multiple teams
cgl_teams = pd.DataFrame([
    {'team': 'Cincinnati Bengals',     'ppg': 28.8, 'opp_ppg': 20.4, 'passer_rating': 115.9, 'opp_passer_rating': 86.5, 'ypp': 6.1, 'opp_ypp': 5.5, 'rush_ypc': 3.8, 'third_down_pct': 50, 'turnovers_pg': 0.9, 'opp_turnovers_pg': 1.18},
    {'team': 'Cleveland Browns',    'ppg': 18.3, 'opp_ppg': 21.5, 'passer_rating': 91.7,  'opp_passer_rating': 86.7, 'ypp': 5.1, 'opp_ypp': 5.1, 'rush_ypc': 3.8, 'third_down_pct': 35.1, 'turnovers_pg': 1.2, 'opp_turnovers_pg': 1.18},
    {'team': 'Atlanta Falcons',   'ppg': 19.5, 'opp_ppg': 26.0, 'passer_rating': 72, 'opp_passer_rating': 99.4, 'ypp': 5.5, 'opp_ypp': 5.5, 'rush_ypc': 4.8, 'third_down_pct': 34.2, 'turnovers_pg': 2.1, 'opp_turnovers_pg': 1},
    {'team': 'Detroit Lions',   'ppg': 29.4, 'opp_ppg': 23.3, 'passer_rating': 106.4,  'opp_passer_rating': 96.0, 'ypp': 7.4, 'opp_ypp': 5.2, 'rush_ypc': 4.8, 'third_down_pct': 41, 'turnovers_pg': 0.7, 'opp_turnovers_pg': 0.9},
    {'team': 'Tampa Bay Buccaneers',     'ppg': 22.1, 'opp_ppg': 22.5, 'passer_rating': 73.8,  'opp_passer_rating': 81.6,'ypp': 5.0, 'opp_ypp': 5.5, 'rush_ypc': 5.2, 'third_down_pct': 39.2, 'turnovers_pg': 1.5, 'opp_turnovers_pg': 2.0},
    {'team': 'LA Chargers',      'ppg': 16.2, 'opp_ppg': 27.4, 'passer_rating': 72.4,  'opp_passer_rating': 98.1,'ypp': 4.7, 'opp_ypp': 5.6, 'rush_ypc': 4.3, 'third_down_pct': 34.2, 'turnovers_pg': 2.0, 'opp_turnovers_pg': 1.4},
    {'team': 'New Orleans Saints',      'ppg': 20.4, 'opp_ppg': 25.1, 'passer_rating': 86.1,  'opp_passer_rating': 97.5,'ypp': 4.7, 'opp_ypp': 5.5, 'rush_ypc': 3.7, 'third_down_pct': 42.8, 'turnovers_pg': 1.8, 'opp_turnovers_pg': 1},
    {'team': 'Green Bay Packers',      'ppg': 21.7, 'opp_ppg': 22.5, 'passer_rating': 94.2,  'opp_passer_rating': 78.3,'ypp': 5.5, 'opp_ypp': 4.9, 'rush_ypc': 3.1, 'third_down_pct': 36.5, 'turnovers_pg': 1.6, 'opp_turnovers_pg': 1.9},
])

predictor = GridironMatchPredictor()

upcoming_slate = [
    ('Cleveland Browns', 'Cincinnati Bengals', False),    
    ('Atlanta Falcons', 'Detroit Lions', False),   
    ('Tampa Bay Buccaneers', 'LA Chargers', False), 
    ('New Orleans Saints', 'Green Bay Packers', False)
]

print("--- UPCOMING MATCHUP PROJECTIONS ---")
print(predictor.predict_from_team_table(cgl_teams, upcoming_slate).to_string(index=False))
