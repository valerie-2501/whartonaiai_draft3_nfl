import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb


class UniversalMatchPredictor:
    def __init__(self, short_span=4, long_span=12, min_autocorr=0.05):
        self.short_span = short_span
        self.long_span = long_span
        self.min_autocorr = min_autocorr
        self.valid_metrics_ = []

    def _discover_metrics(self, df):
        """Automatically detect paired *_a and *_b numeric stat columns."""
        a_cols = {c[:-2] for c in df.columns if c.endswith('_a') and c not in ['entity_a', 'score_a']}
        b_cols = {c[:-2] for c in df.columns if c.endswith('_b') and c not in ['entity_b', 'score_b']}
        return sorted(list(a_cols.intersection(b_cols)))

    def _build_entity_history(self, df, metrics):
        """Reshape matches into entity-level logs and compute lagged EWMA + volatility."""
        side_a = df[['match_id', 'round_idx', 'entity_a', 'entity_b'] + [f'{m}_a' for m in metrics] + [f'{m}_b' for m in metrics]].copy()
        side_a.columns = ['match_id', 'round_idx', 'entity', 'opponent'] + [f'off_{m}' for m in metrics] + [f'def_{m}' for m in metrics]

        side_b = df[['match_id', 'round_idx', 'entity_b', 'entity_a'] + [f'{m}_b' for m in metrics] + [f'{m}_a' for m in metrics]].copy()
        side_b.columns = ['match_id', 'round_idx', 'entity', 'opponent'] + [f'off_{m}' for m in metrics] + [f'def_{m}' for m in metrics]

        logs = pd.concat([side_a, side_b], ignore_index=True).sort_values(['entity', 'round_idx'])

        # Filter out pure-noise metrics using lag-1 autocorrelation
        self.valid_metrics_ = []
        for m in metrics:
            lag_corr = logs.groupby('entity')[f'off_{m}'].apply(lambda s: s.autocorr(lag=1)).mean()
            if pd.notna(lag_corr) and lag_corr >= self.min_autocorr:
                self.valid_metrics_.append(m)

        if not self.valid_metrics_:
            self.valid_metrics_ = metrics  # Fallback if all metrics are noisy

        feat_cols = []
        for m in self.valid_metrics_:
            for prefix in ['off', 'def']:
                col = f'{prefix}_{m}'
                # Strict shift(1) ensures zero leakage from current match
                shifted = logs.groupby('entity')[col].shift(1)
                logs[f'{col}_short'] = shifted.groupby(logs['entity']).transform(
                    lambda x: x.ewm(span=self.short_span, min_periods=1).mean()
                ).fillna(0.0)
                logs[f'{col}_long'] = shifted.groupby(logs['entity']).transform(
                    lambda x: x.ewm(span=self.long_span, min_periods=1).mean()
                ).fillna(0.0)
                logs[f'{col}_vol'] = shifted.groupby(logs['entity']).transform(
                    lambda x: x.rolling(self.long_span, min_periods=2).std()
                ).fillna(0.0)
                feat_cols.extend([f'{col}_short', f'{col}_long', f'{col}_vol'])

        return logs[['match_id', 'entity'] + feat_cols], feat_cols

    def prepare_matchups(self, df):
        """Construct symmetrized net matchup differentials for any dataset."""
        df = df.sort_values('round_idx').reset_index(drop=True).copy()
        df['margin'] = df['score_a'] - df['score_b']
        if 'is_neutral' not in df.columns:
            df['is_neutral'] = 0

        raw_metrics = self._discover_metrics(df)
        entity_hist, feat_cols = self._build_entity_history(df, raw_metrics)

        merged = (
            df.merge(entity_hist, left_on=['match_id', 'entity_a'], right_on=['match_id', 'entity'])
            .rename(columns={c: f'a_{c}' for c in feat_cols})
            .drop(columns=['entity'])
            .merge(entity_hist, left_on=['match_id', 'entity_b'], right_on=['match_id', 'entity'])
            .rename(columns={c: f'b_{c}' for c in feat_cols})
            .drop(columns=['entity'])
        )

        # Build net offensive-vs-defensive matchup differentials
        X_cols = ['home_adv']
        merged['home_adv'] = np.where(merged['is_neutral'] == 1, 0.0, 1.0)

        for m in self.valid_metrics_:
            for horizon in ['short', 'long']:
                net_col = f'net_{m}_{horizon}'
                merged[net_col] = (
                    (merged[f'a_off_{m}_{horizon}'] - merged[f'b_def_{m}_{horizon}']) -
                    (merged[f'b_off_{m}_{horizon}'] - merged[f'a_def_{m}_{horizon}'])
                )
                X_cols.append(net_col)

            vol_col = f'diff_vol_{m}'
            merged[vol_col] = merged[f'a_off_{m}_vol'] - merged[f'b_off_{m}_vol']
            X_cols.append(vol_col)

        return merged, X_cols

    def walk_forward_evaluate(self, df, start_round=5):
        """Run expanding-window walk-forward validation across any round schedule."""
        data, X_cols = self.prepare_matchups(df)
        preds = []

        for r in sorted(data['round_idx'].unique()):
            if r < start_round:
                continue
            train = data[data['round_idx'] < r]
            test = data[data['round_idx'] == r]
            if len(train) < 20 or len(test) == 0:
                continue

            # Scale target margin by training-fold std for scale invariance
            margin_std = max(train['margin'].std(), 1e-5)
            X_tr, y_tr_z = train[X_cols].copy(), train['margin'] / margin_std
            X_te = test[X_cols].copy()

            # Enforce symmetry on neutral-site training rows
            neutral_tr = train['is_neutral'] == 1
            if neutral_tr.any():
                X_tr = pd.concat([X_tr, -X_tr[neutral_tr]], ignore_index=True)
                y_tr_z = pd.concat([y_tr_z, -y_tr_z[neutral_tr]], ignore_index=True)

            # 1. Antisymmetric Ridge (fit_intercept=False preserves exact symmetry)
            ridge = make_pipeline(StandardScaler(with_mean=False), RidgeCV(alphas=np.logspace(0, 3, 20), fit_intercept=False))
            ridge.fit(X_tr, y_tr_z)
            pred_z_ridge = ridge.predict(X_te)

            # 2. Regularized LightGBM
            gbdt = lgb.LGBMRegressor(n_estimators=100, max_depth=2, learning_rate=0.03, reg_lambda=15.0, random_state=42, verbose=-1)
            gbdt.fit(X_tr, y_tr_z)
            pred_z_gbdt = gbdt.predict(X_te)

            pred_z = 0.6 * pred_z_ridge + 0.4 * pred_z_gbdt
            fold_out = test[['match_id', 'round_idx', 'entity_a', 'entity_b', 'margin']].copy()
            fold_out['pred_margin'] = pred_z * margin_std
            fold_out['win_prob_a'] = norm.cdf(pred_z)
            preds.append(fold_out)

        res = pd.concat(preds, ignore_index=True)
        decided = res[res['margin'] != 0]
        print(f"Selected Signal Metrics: {self.valid_metrics_}")
        print(f"Walk-Forward MAE: {mean_absolute_error(res['margin'], res['pred_margin']):.3f}")
        print(f"Win Accuracy: {np.mean((decided['pred_margin'] > 0) == (decided['margin'] > 0)) * 100:.2f}%")
        print(f"Brier Score: {brier_score_loss((decided['margin'] > 0).astype(int), decided['win_prob_a']):.4f}")
        return res


# --- EXAMPLE: PLUGGING IN A FICTIONAL DATASET ("CYBERBALL") ---
rng = np.random.default_rng(42)
teams = [f'Faction_{i}' for i in range(12)]
true_skill = {t: rng.normal(0, 1) for t in teams}
rows = []
match_id = 0

for rnd in range(1, 21):
    shuffled = rng.permutation(teams)
    for i in range(0, len(teams), 2):
        a, b = shuffled[i], shuffled[i + 1]
        diff = true_skill[a] - true_skill[b]
        # 'plasma_eff' tracks true skill; 'coin_luck' is pure random noise
        rows.append({
            'match_id': match_id,
            'round_idx': rnd,
            'entity_a': a,
            'entity_b': b,
            'is_neutral': 1,
            'plasma_eff_a': 50 + 8 * true_skill[a] + rng.normal(0, 4),
            'plasma_eff_b': 50 + 8 * true_skill[b] + rng.normal(0, 4),
            'coin_luck_a': rng.normal(10, 5),
            'coin_luck_b': rng.normal(10, 5),
            'score_a': max(0, round(20 + 6 * diff + rng.normal(0, 5))),
            'score_b': max(0, round(20 - 6 * diff + rng.normal(0, 5))),
        })
        match_id += 1

fictional_df = pd.DataFrame(rows)
predictor = UniversalMatchPredictor()
results = predictor.walk_forward_evaluate(fictional_df, start_round=5)