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
    League-agnostic American football prediction engine combining:
      1. Dynamic Elo ratings for seasons with autocorrelation-adjusted Margin-of-Victory multipliers
      2. Opponent-adjusted box-score efficiency (Ridge SRS)
      3. Rolling EWMA box-score differentials & Football Pythagorean expectation
    """

    def __init__(
        self,
        ewma_span=6,
        pyth_exp=2.37,
        srs_alpha=10.0,
        elo_k=20.0,
        elo_hfa=65.0,
        elo_revert=1 / 3,
        elo_init=1500.0,
    ):
        self.ewma_span = ewma_span
        self.pyth_exp = pyth_exp
        self.srs_alpha = srs_alpha
        self.elo_k = elo_k
        self.elo_hfa = elo_hfa
        self.elo_revert = elo_revert
        self.elo_init = elo_init

        self.model_ridge_ = None
        self.model_xgb_ = None
        self.feature_cols_ = []
        self.margin_std_ = 14.0
        self.league_avg_total_ = 45.0
        self.current_elo_ = {}

    def _compute_elo_history(self, df):
        """
        Sequentially compute pre-game Elo ratings and MoV-adjusted post-game updates.
        Guarantees zero future leakage by recording ratings prior to each match update.
        """
        sort_cols = ['season', 'round_idx', 'match_id'] if 'season' in df.columns else ['round_idx', 'match_id']
        df = df.sort_values(sort_cols).reset_index(drop=True).copy()

        ratings = {}
        last_season = {}

        pre_a_list, pre_b_list = [], []
        elo_diff_list, elo_prob_list = [], []

        for row in df.itertuples(index=False):
            team_a, team_b = row.team_a, row.team_b
            season = getattr(row, 'season', 1)
            is_neutral = getattr(row, 'is_neutral', 0)

            # Initialize unseen teams at league baseline
            for t in (team_a, team_b):
                if t not in ratings:
                    ratings[t] = self.elo_init
                    last_season[t] = season
                elif season != last_season[t]:
                    # Regress toward league mean between seasons
                    ratings[t] = (1.0 - self.elo_revert) * ratings[t] + self.elo_revert * self.elo_init
                    last_season[t] = season

            r_a, r_b = ratings[team_a], ratings[team_b]
            hfa = 0.0 if is_neutral == 1 else self.elo_hfa
            elo_diff = (r_a - r_b) + hfa
            exp_a = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

            # Store strictly pre-game Elo features
            pre_a_list.append(r_a)
            pre_b_list.append(r_b)
            elo_diff_list.append(elo_diff)
            elo_prob_list.append(exp_a)

            # Update ratings if game score is available
            if pd.notna(row.pts_a) and pd.notna(row.pts_b):
                margin = row.pts_a - row.pts_b
                if margin > 0:
                    s_a = 1.0
                    winner_elo_diff = elo_diff
                elif margin < 0:
                    s_a = 0.0
                    winner_elo_diff = -elo_diff
                else:
                    s_a = 0.5
                    winner_elo_diff = 0.0

                # Autocorrelation-adjusted Margin-of-Victory multiplier
                autocorr_denom = 1.0 if margin == 0 else max(winner_elo_diff * 0.001 + 2.2, 0.5)
                mov_mult = np.log(abs(margin) + 1.0) * (2.2 / autocorr_denom)

                shift = self.elo_k * mov_mult * (s_a - exp_a)
                ratings[team_a] = r_a + shift
                ratings[team_b] = r_b - shift

        df['a_pre_elo'] = pre_a_list
        df['b_pre_elo'] = pre_b_list
        df['elo_diff'] = elo_diff_list
        df['elo_win_prob'] = elo_prob_list
        self.current_elo_ = ratings.copy()
        return df

    def _compute_srs_adjustments(self, past_games, stat_col):
        """Solve an opponent-adjusted Ridge system (generic DVOA / SRS) using prior games."""
        teams = sorted(set(past_games['team_a']).union(set(past_games['team_b'])))
        team_idx = {t: i for i, t in enumerate(teams)}
        n_teams, n_games = len(teams), len(past_games)

        if n_games < 6 or n_teams < 3:
            return {t: 0.0 for t in teams}, {t: 0.0 for t in teams}

        X = np.zeros((2 * n_games, 2 * n_teams))
        y = np.zeros(2 * n_games)

        a_idx = past_games['team_a'].map(team_idx).values
        b_idx = past_games['team_b'].map(team_idx).values
        val_a = past_games[f'{stat_col}_a'].values
        val_b = past_games[f'{stat_col}_b'].values
        league_mean = np.nanmean(np.concatenate([val_a, val_b]))

        for g in range(n_games):
            X[2 * g, a_idx[g]] = 1.0
            X[2 * g, n_teams + b_idx[g]] = 1.0
            y[2 * g] = val_a[g] - league_mean

            X[2 * g + 1, b_idx[g]] = 1.0
            X[2 * g + 1, n_teams + a_idx[g]] = 1.0
            y[2 * g + 1] = val_b[g] - league_mean

        reg = self.srs_alpha * np.eye(2 * n_teams)
        ratings = np.linalg.solve(X.T @ X + reg, X.T @ y)

        off_srs = {teams[i]: ratings[i] for i in range(n_teams)}
        def_srs = {teams[i]: ratings[n_teams + i] for i in range(n_teams)}
        return off_srs, def_srs

    def _engineer_game_features(self, df):
        """Build combined Elo, SRS, Pythagorean, and EWMA box-score matchup features."""
        df = self._compute_elo_history(df)
        df['margin'] = df['pts_a'] - df['pts_b']
        df['total_pts'] = df['pts_a'] + df['pts_b']
        if 'is_neutral' not in df.columns:
            df['is_neutral'] = 0

        # Global chronological index across multi-season schedules
        if 'season' in df.columns:
            df['chrono_idx'] = df['season'] * 100 + df['round_idx']
        else:
            df['chrono_idx'] = df['round_idx']

        if 'plays_a' in df.columns and 'plays_b' in df.columns:
            df['ppp_a'] = df['pts_a'] / df['plays_a'].clip(lower=1)
            df['ppp_b'] = df['pts_b'] / df['plays_b'].clip(lower=1)

        excluded = {'team_a', 'team_b', 'a_pre_elo', 'b_pre_elo'}
        base_stats = sorted(list(
            {c[:-2] for c in df.columns if c.endswith('_a') and c not in excluded}
            .intersection({c[:-2] for c in df.columns if c.endswith('_b') and c not in excluded})
        ))

        side_a = df[['match_id', 'chrono_idx', 'team_a', 'team_b'] + [f'{s}_a' for s in base_stats] + [f'{s}_b' for s in base_stats]].copy()
        side_a.columns = ['match_id', 'chrono_idx', 'team', 'opp'] + [f'off_{s}' for s in base_stats] + [f'def_{s}' for s in base_stats]

        side_b = df[['match_id', 'chrono_idx', 'team_b', 'team_a'] + [f'{s}_b' for s in base_stats] + [f'{s}_a' for s in base_stats]].copy()
        side_b.columns = ['match_id', 'chrono_idx', 'team', 'opp'] + [f'off_{s}' for s in base_stats] + [f'def_{s}' for s in base_stats]

        logs = pd.concat([side_a, side_b], ignore_index=True).sort_values(['team', 'chrono_idx'])

        roll_cols = []
        for s in base_stats:
            for side in ['off', 'def']:
                col = f'{side}_{s}'
                r_col = f'roll_{col}'
                logs[r_col] = (
                    logs.groupby('team')[col]
                    .transform(lambda x: x.shift(1).ewm(span=self.ewma_span, min_periods=1).mean())
                )
                logs[r_col] = logs[r_col].fillna(logs.groupby('chrono_idx')[r_col].transform('mean')).fillna(0.0)
                roll_cols.append(r_col)

        pf = logs['roll_off_pts'].clip(lower=1.0)
        pa = logs['roll_def_pts'].clip(lower=1.0)
        logs['roll_pyth'] = (pf ** self.pyth_exp) / ((pf ** self.pyth_exp) + (pa ** self.pyth_exp))
        roll_cols.append('roll_pyth')

        merged = (
            df.merge(logs[['match_id', 'team'] + roll_cols], left_on=['match_id', 'team_a'], right_on=['match_id', 'team'])
            .rename(columns={c: f'a_{c}' for c in roll_cols})
            .drop(columns=['team'])
            .merge(logs[['match_id', 'team'] + roll_cols], left_on=['match_id', 'team_b'], right_on=['match_id', 'team'])
            .rename(columns={c: f'b_{c}' for c in roll_cols})
            .drop(columns=['team'])
        )

        srs_targets = [s for s in ['pts', 'ypp', 'passer_rating'] if s in base_stats]
        for s in srs_targets:
            merged[f'srs_net_{s}'] = 0.0

        for c_idx in sorted(merged['chrono_idx'].unique()):
            past = df[df['chrono_idx'] < c_idx]
            idx_c = merged['chrono_idx'] == c_idx
            for s in srs_targets:
                off_srs, def_srs = self._compute_srs_adjustments(past, s)
                a_off = merged.loc[idx_c, 'team_a'].map(off_srs).fillna(0.0)
                b_def = merged.loc[idx_c, 'team_b'].map(def_srs).fillna(0.0)
                b_off = merged.loc[idx_c, 'team_b'].map(off_srs).fillna(0.0)
                a_def = merged.loc[idx_c, 'team_a'].map(def_srs).fillna(0.0)
                merged.loc[idx_c, f'srs_net_{s}'] = (a_off + b_def) - (b_off + a_def)

        # Include pre-game Elo differential alongside home advantage and Pythagorean edge
        X_cols = ['home_adv', 'elo_diff', 'diff_pyth']
        merged['home_adv'] = np.where(merged['is_neutral'] == 1, 0.0, 1.0)
        merged['diff_pyth'] = merged['a_roll_pyth'] - merged['b_roll_pyth']

        for s in base_stats:
            net_col = f'net_{s}'
            if 'turnover' in s:
                merged[net_col] = (
                    (merged[f'b_roll_off_{s}'] - merged[f'a_roll_def_{s}']) -
                    (merged[f'a_roll_off_{s}'] - merged[f'b_roll_def_{s}'])
                )
            else:
                merged[net_col] = (
                    (merged[f'a_roll_off_{s}'] - merged[f'b_roll_def_{s}']) -
                    (merged[f'b_roll_off_{s}'] - merged[f'a_roll_def_{s}'])
                )
            X_cols.append(net_col)

        for s in srs_targets:
            X_cols.append(f'srs_net_{s}')

        self.feature_cols_ = X_cols
        return merged

    def fit_and_evaluate(self, games_df, start_chrono_idx=4):
        """Train and evaluate via expanding-window walk-forward validation."""
        data = self._engineer_game_features(games_df)
        preds = []

        for c_idx in sorted(data['chrono_idx'].unique()):
            if c_idx < start_chrono_idx:
                continue
            train = data[data['chrono_idx'] < c_idx]
            test = data[data['chrono_idx'] == c_idx]
            if len(train) < 15 or len(test) == 0:
                continue

            margin_std = max(train['margin'].std(), 1.0)
            X_tr, y_tr_z = train[self.feature_cols_].copy(), train['margin'] / margin_std
            X_te = test[self.feature_cols_].copy()

            neutral = train['is_neutral'] == 1
            if neutral.any():
                X_tr = pd.concat([X_tr, -X_tr[neutral]], ignore_index=True)
                y_tr_z = pd.concat([y_tr_z, -y_tr_z[neutral]], ignore_index=True)

            ridge = make_pipeline(
                StandardScaler(with_mean=False),
                RidgeCV(alphas=np.logspace(0, 3, 25), fit_intercept=False)
            ).fit(X_tr, y_tr_z)

            xgb = XGBRegressor(
                n_estimators=100, max_depth=2, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=20.0, random_state=42
            ).fit(X_tr, y_tr_z)

            pred_z = 0.65 * ridge.predict(X_te) + 0.35 * xgb.predict(X_te)
            fold_out = test[['match_id', 'chrono_idx', 'team_a', 'team_b', 'a_pre_elo', 'b_pre_elo', 'margin']].copy()
            fold_out['pred_spread'] = pred_z * margin_std
            fold_out['win_prob_a'] = norm.cdf(pred_z)
            preds.append(fold_out)

        # Fit final production models on full historical dataset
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

    def get_elo_standings(self):
        """Return current post-game Elo rankings across all tracked teams."""
        return (
            pd.DataFrame(list(self.current_elo_.items()), columns=['Team', 'Elo'])
            .sort_values('Elo', ascending=False)
            .reset_index(drop=True)
        )

    def predict_from_team_table(self, team_stats_df, matchups, home_field_pts=2.5, elo_weight=0.40):
        """
        Predict upcoming games from a team summary table, automatically blending
        tracked or provided Elo ratings with box-score efficiency Z-scores.
        """
        df = team_stats_df.set_index('team').copy()

        # Attach tracked Elo ratings if not explicitly supplied in the table
        if 'elo' not in df.columns and self.current_elo_:
            df['elo'] = df.index.map(self.current_elo_).fillna(self.elo_init)

        z_df = (df - df.mean()) / df.std(ddof=0).replace(0, 1.0)
        domain_weights = {
            'ppg': 0.28, 'opp_ppg': -0.28,
            'passer_rating': 0.24, 'opp_passer_rating': -0.22,
            'ypp': 0.20, 'opp_ypp': -0.20,
            'rush_ypc': 0.10, 'opp_rush_ypc': -0.10,
            'third_down_pct': 0.12, 'opp_third_down_pct': -0.12,
            'turnovers_pg': -0.14, 'opp_turnovers_pg': 0.14,
        }

        available = [c for c in domain_weights if c in z_df.columns]
        power_z = sum(z_df[c] * domain_weights[c] for c in available)
        box_power_pts = (power_z / max(power_z.std(), 1e-5)) * 7.0

        league_std = max(df['ppg'].std() * 2.1, 12.5) if 'ppg' in df.columns else 13.5
        predictions = []

        for home_team, away_team, is_neutral in matchups:
            hfa = 0.0 if is_neutral else home_field_pts
            box_spread = (box_power_pts[home_team] - box_power_pts[away_team]) + hfa

            if 'elo' in df.columns:
                hfa_elo = 0.0 if is_neutral else self.elo_hfa
                # Standard conversion: ~25 Elo points = 1 point of spread
                elo_spread = ((df.loc[home_team, 'elo'] - df.loc[away_team, 'elo']) + hfa_elo) / 25.0
                pred_margin = (1.0 - elo_weight) * box_spread + elo_weight * elo_spread
            else:
                pred_margin = box_spread

            win_prob = norm.cdf(pred_margin / league_std)
            predictions.append({
                'Home/Team A': home_team,
                'Away/Team B': away_team,
                'Elo A / B': f"{df.loc[home_team, 'elo']:.0f} / {df.loc[away_team, 'elo']:.0f}" if 'elo' in df.columns else 'N/A',
                'Predicted Spread (A)': round(pred_margin, 1),
                'Win Prob (A)': f"{win_prob * 100:.1f}%"
            })

        return pd.DataFrame(predictions)


# =====================================================================
# DEMONSTRATION: 2-SEASON SIMULATED NON-NFL LEAGUE WITH ELO + BOX SCORES
# =====================================================================
rng = np.random.default_rng(7)
teams = [
    'Austin Outlaws', 'Chicago Ironmen', 'Seattle Cascadia', 'Boston Minutemen',
    'Atlanta Vipers', 'Denver Summit', 'Orlando Storm', 'Portland Pioneers'
]
true_strength = {t: rng.normal(0, 1.1) for t in teams}
rows = []
match_id = 1

for season in [1, 2]:
    for rnd in range(1, 11):
        order = rng.permutation(teams)
        for i in range(0, len(teams), 2):
            a, b = order[i], order[i + 1]
            diff = true_strength[a] - true_strength[b]
            pts_a = max(0, round(24 + 6.5 * diff + 2.5 + rng.normal(0, 8)))
            pts_b = max(0, round(24 - 6.5 * diff + rng.normal(0, 8)))
            rows.append({
                'match_id': match_id,
                'season': season,
                'round_idx': rnd,
                'team_a': a,
                'team_b': b,
                'is_neutral': 0,
                'pts_a': pts_a,
                'pts_b': pts_b,
                'ypp_a': round(5.5 + 0.7 * true_strength[a] + rng.normal(0, 0.6), 2),
                'ypp_b': round(5.5 + 0.7 * true_strength[b] + rng.normal(0, 0.6), 2),
                'passer_rating_a': round(90 + 12 * true_strength[a] + rng.normal(0, 10), 1),
                'passer_rating_b': round(90 + 12 * true_strength[b] + rng.normal(0, 10), 1),
                'turnovers_a': max(0, int(rng.poisson(1.4 - 0.25 * true_strength[a]))),
                'turnovers_b': max(0, int(rng.poisson(1.4 - 0.25 * true_strength[b]))),
            })
            match_id += 1

games_history = pd.DataFrame(rows)
predictor = GridironMatchPredictor(elo_k=22.0, elo_hfa=65.0)
eval_results = predictor.fit_and_evaluate(games_history, start_chrono_idx=105)

print("\n--- CURRENT ELO STANDINGS ---")
print(predictor.get_elo_standings().round(1).to_string(index=False))
