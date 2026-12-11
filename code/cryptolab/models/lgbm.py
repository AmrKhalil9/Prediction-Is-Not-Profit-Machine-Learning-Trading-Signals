"""Pooled LightGBM BUY and SELL models: one config, class weights, early stopping
on val, fixed seeds, and probability calibration (isotonic or Platt) fit on val.

Both models are trained the same way (train_binary_model), pooled across pairs
with "pair" as a categorical feature; only the label column/positive class and
feature list differ (see cryptolab.models.data).
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from cryptolab.models.data import (
    BUY_FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    SELL_FEATURE_COLUMNS,
    assert_features_clean,
)


@dataclass(frozen=True)
class LGBMConfig:
    seed: int = 42
    num_leaves: int = 31
    learning_rate: float = 0.05
    max_boost_rounds: int = 2000
    early_stopping_rounds: int = 50
    min_child_samples: int = 50
    calibration_method: str = "isotonic"  # "isotonic" or "sigmoid" (Platt)
    ece_bins: int = 10


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width-bin ECE: sum over bins of (bin weight) * |accuracy - confidence|."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if len(probs) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (probs >= lo) & (probs < hi)
        else:
            mask = (probs >= lo) & (probs <= hi)
        k = int(mask.sum())
        if k == 0:
            continue
        confidence = probs[mask].mean()
        accuracy = labels[mask].mean()
        ece += (k / n) * abs(accuracy - confidence)
    return float(ece)


class _IsotonicCalibrator:
    def __init__(self, model: IsotonicRegression):
        self.model = model

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(np.asarray(raw_probs, dtype=float)), 0.0, 1.0)


class _SigmoidCalibrator:
    def __init__(self, model: LogisticRegression):
        self.model = model

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_probs, dtype=float).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1]


def fit_calibrator(raw_probs: np.ndarray, labels: np.ndarray, method: str):
    raw_probs = np.asarray(raw_probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(raw_probs, labels)
        return _IsotonicCalibrator(model)
    if method == "sigmoid":
        model = LogisticRegression()
        model.fit(raw_probs.reshape(-1, 1), labels)
        return _SigmoidCalibrator(model)
    raise ValueError(f"unknown calibration method {method!r}")


@dataclass
class TrainedModel:
    booster: lgb.Booster
    calibrator: object
    feature_cols: list[str]
    categorical_cols: list[str]
    pair_categories: list[str]
    label_col: str
    positive_label: str
    best_iteration: int
    scale_pos_weight: float
    ece_before: float
    ece_after: float
    n_train: int
    n_val: int


def _encode(df: pd.DataFrame, feature_cols: list[str], categorical_cols: list[str], categories: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for col in categorical_cols:
        X[col] = pd.Categorical(X[col], categories=categories)
    return X


def train_binary_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    label_col: str,
    positive_label: str,
    cfg: LGBMConfig = LGBMConfig(),
) -> TrainedModel:
    assert_features_clean(feature_cols)
    if train_df.empty:
        raise ValueError("train_binary_model: empty training set")
    if val_df.empty:
        raise ValueError("train_binary_model: empty validation set (needed for early stopping/calibration)")

    categories = sorted(set(train_df["pair"].unique()) | set(val_df["pair"].unique()))
    X_train = _encode(train_df, feature_cols, categorical_cols, categories)
    X_val = _encode(val_df, feature_cols, categorical_cols, categories)
    y_train = (train_df[label_col] == positive_label).astype(int).to_numpy()
    y_val = (val_df[label_col] == positive_label).astype(int).to_numpy()

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_leaves": cfg.num_leaves,
        "learning_rate": cfg.learning_rate,
        "min_child_samples": cfg.min_child_samples,
        "scale_pos_weight": scale_pos_weight,
        "seed": cfg.seed,
        "feature_fraction_seed": cfg.seed,
        "bagging_seed": cfg.seed,
        "data_random_seed": cfg.seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }

    train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_cols, free_raw_data=False)
    val_set = lgb.Dataset(X_val, label=y_val, categorical_feature=categorical_cols, reference=train_set, free_raw_data=False)

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=cfg.max_boost_rounds,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )
    best_iteration = booster.best_iteration or booster.current_iteration()

    raw_val_probs = booster.predict(X_val, num_iteration=best_iteration)
    ece_before = expected_calibration_error(raw_val_probs, y_val, cfg.ece_bins)

    calibrator = fit_calibrator(raw_val_probs, y_val, cfg.calibration_method)
    calibrated_val_probs = calibrator.transform(raw_val_probs)
    ece_after = expected_calibration_error(calibrated_val_probs, y_val, cfg.ece_bins)

    return TrainedModel(
        booster=booster,
        calibrator=calibrator,
        feature_cols=list(feature_cols),
        categorical_cols=list(categorical_cols),
        pair_categories=categories,
        label_col=label_col,
        positive_label=positive_label,
        best_iteration=best_iteration,
        scale_pos_weight=scale_pos_weight,
        ece_before=ece_before,
        ece_after=ece_after,
        n_train=len(train_df),
        n_val=len(val_df),
    )


def train_buy_model(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: LGBMConfig = LGBMConfig()) -> TrainedModel:
    return train_binary_model(
        train_df, val_df,
        feature_cols=BUY_FEATURE_COLUMNS,
        categorical_cols=CATEGORICAL_COLUMNS,
        label_col="buy_label",
        positive_label="WIN",
        cfg=cfg,
    )


def train_sell_model(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: LGBMConfig = LGBMConfig()) -> TrainedModel:
    return train_binary_model(
        train_df, val_df,
        feature_cols=SELL_FEATURE_COLUMNS,
        categorical_cols=CATEGORICAL_COLUMNS,
        label_col="sell_label",
        positive_label="EXIT",
        cfg=cfg,
    )


def predict_proba(model: TrainedModel, df: pd.DataFrame) -> np.ndarray:
    """Calibrated P(positive_label) for each row of `df`. `df` must contain
    model.feature_cols; a "pair" value not seen at training time becomes an
    unmatched category (NaN code), which LightGBM treats as a missing value."""
    X = _encode(df, model.feature_cols, model.categorical_cols, model.pair_categories)
    raw = model.booster.predict(X, num_iteration=model.best_iteration)
    return model.calibrator.transform(np.asarray(raw))


def feature_importance(model: TrainedModel, importance_type: str = "gain") -> pd.DataFrame:
    names = model.booster.feature_name()
    values = model.booster.feature_importance(importance_type=importance_type)
    df = pd.DataFrame({"feature": names, "importance": values})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)
