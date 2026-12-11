"""CPU-only post-review learners, chosen using validation data only."""
from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd

from cryptolab.models.data import BUY_FEATURE_COLUMNS


def random_configs(seed, n=30):
    """Thirty unique seeded LightGBM configurations; never inspect test outcomes."""
    from cryptolab.models.lgbm import LGBMConfig
    rng, configs, seen = np.random.default_rng(seed), [], set()
    while len(configs) < n:
        values = (int(rng.choice([7, 15, 31, 63])), float(rng.choice([.01, .03, .05, .1])),
                  int(rng.choice([20, 50, 100, 200])))
        if values not in seen:
            seen.add(values)
            configs.append(LGBMConfig(seed=seed, num_leaves=values[0], learning_rate=values[1],
                                      min_child_samples=values[2]))
    return configs


def fit_review(train, val, name, seed, *, candles, cfg, min_trades, thresholds, lookup,
               delisting='none', sample_end=None):
    """Same executed-trade threshold objective and execution policy (delisting, sample_end) as primary runs;
    no test rows consulted."""
    from cryptolab.models.lgbm import expected_calibration_error, train_buy_model, _encode
    from cryptolab.research.walkforward import choose_threshold
    audit = {'label': 'post-review robustness'}
    if name == 'lgbm_search':
        best, score, records = None, -np.inf, []
        for config in random_configs(seed):
            model = train_buy_model(train, val, config)
            def predict(df, fitted=model):
                return fitted.booster.predict(_encode(df, fitted.feature_cols, fitted.categorical_cols,
                    fitted.pair_categories), num_iteration=fitted.best_iteration)
            probs = predict(val)
            threshold, selection = choose_threshold(candles, val, probs, cfg,
                                                     min_trades=min_trades, thresholds=thresholds,
                                                     delisting=delisting, sample_end=sample_end)
            qualified = [s['mean_net'] for s in selection if s['n_trades'] >= min_trades]
            value = max(qualified) if qualified else -np.inf
            records.append({'config': asdict(config), 'selection': selection,
                            'best_mean_net': float(value) if np.isfinite(value) else None})
            if best is None or value > score:
                best, score = predict, value
        predict = best
        audit['configs'] = records
    elif name == 'catboost':
        from catboost import CatBoostClassifier
        def inputs(df):
            x = df[BUY_FEATURE_COLUMNS].copy()
            numeric = [c for c in x if c != 'pair']
            x[numeric] = x[numeric].replace([np.inf, -np.inf], np.nan)
            return x
        model = CatBoostClassifier(iterations=1000, depth=6, learning_rate=.05,
            loss_function='Logloss', auto_class_weights='Balanced', task_type='CPU', thread_count=1,
            random_seed=seed, verbose=False, allow_writing_files=False)
        model.fit(inputs(train), (train.buy_label == 'WIN').astype(int), cat_features=['pair'],
                  eval_set=(inputs(val), (val.buy_label == 'WIN').astype(int)), early_stopping_rounds=50)
        predict = lambda df: model.predict_proba(inputs(df))[:, 1]
    elif name == 'gru':
        from cryptolab.research.review_gru import fit_gru
        predict, details = fit_gru(train, val, lookup, seed)
        audit.update(details)
    else:
        raise ValueError(name)
    probs = predict(val)
    ece = expected_calibration_error(probs, (val.buy_label == 'WIN').to_numpy())
    return predict, probs, ece, audit
