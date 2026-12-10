"""
models/trainer.py — XGBoost training with time-aware walk-forward CV + Optuna tuning.

Leakage controls
----------------
* Splits are made on TIMESTAMPS, not row numbers. With several symbols
  stacked into one table, one timestamp spans several rows; splitting by
  rows could put BTC at time t in validation and ETH at time t in training.
* A purge gap (in bars) separates each training window from the following
  validation window. It must be at least the label horizon (FORWARD_BARS),
  otherwise the last training labels "see" prices inside the validation window.
"""
from __future__ import annotations

import os
import pickle
from datetime import datetime, timezone

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from config.settings import MODEL_PATH, RANDOM_STATE, EMBARGO_BARS, CONFIDENCE_THRESHOLD
from models.evaluation import classification_metrics, format_classification_metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ─── Walk-Forward Cross-Validation ───────────────────────────────────────────

class WalkForwardCV:
    """
    Expanding (or rolling) walk-forward cross-validation on timestamps.

    The unique timestamps are cut into n_splits + 1 equal blocks. Fold i
    trains on blocks [0..i) (or only block i-1 when expanding=False),
    skips `gap` timestamps, and validates on the next block. Every row that
    shares a timestamp always lands on the same side of a split.
    """

    def __init__(self, n_splits: int = 5, gap: int = EMBARGO_BARS, expanding: bool = True):
        self.n_splits = n_splits
        self.gap = gap              # timestamps (bars) purged between train end and val start
        self.expanding = expanding  # True = expanding window, False = rolling

    @staticmethod
    def _timestamps(X, timestamps=None) -> np.ndarray:
        if timestamps is not None:
            return np.asarray(timestamps)
        if isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(X.index, pd.DatetimeIndex):
            idx = X.index.tz_convert(None) if X.index.tz is not None else X.index
            return idx.to_numpy()
        # Fallback for plain arrays: each row is its own timestamp
        return np.arange(len(X))

    def split(self, X, timestamps=None) -> list[tuple[np.ndarray, np.ndarray]]:
        ts = self._timestamps(X, timestamps)
        uniq = np.unique(ts)                      # sorted
        n = len(uniq)
        block = n // (self.n_splits + 1)
        if block <= self.gap:
            raise ValueError(f"Not enough data: block of {block} bars <= gap of {self.gap} bars")

        splits = []
        for i in range(1, self.n_splits + 1):
            train_end = block * i                             # first timestamp NOT in train
            train_start = 0 if self.expanding else block * (i - 1)
            val_start = train_end + self.gap
            val_end = min(train_end + block, n) if i < self.n_splits else n
            if val_start >= val_end:
                continue
            train_mask = (ts >= uniq[train_start]) & (ts < uniq[train_end])
            val_mask = (ts >= uniq[val_start]) & (ts <= uniq[val_end - 1])
            splits.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask)))
        return splits


# ─── Model Trainer ───────────────────────────────────────────────────────────

def base_params(y) -> dict:
    """Fixed (non-tuned) XGBoost settings, including the class-imbalance weight."""
    y = np.asarray(y)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return {
        "scale_pos_weight": neg / pos if pos > 0 else 1.0,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbosity": 0,
    }


class ModelTrainer:
    def __init__(self, model_path=MODEL_PATH):
        self.model: xgb.XGBClassifier | None = None
        self.model_path = model_path
        self.feature_cols: list[str] | None = None
        self.metadata: dict = {}

    # ── Optuna objective ─────────────────────────────────────────────
    def _objective(self, trial: optuna.Trial, X, y, cv: WalkForwardCV) -> float:
        """Single Optuna trial: train with sampled params, score via walk-forward CV."""
        from sklearn.metrics import roc_auc_score

        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        }

        auc_scores = []
        for train_idx, val_idx in cv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            clf = xgb.XGBClassifier(**params, **base_params(y_tr))
            clf.fit(X_tr, y_tr, verbose=False)
            prob = clf.predict_proba(X_val)[:, 1]
            auc_scores.append(roc_auc_score(y_val, prob))
        return float(np.mean(auc_scores))

    # ── Optuna tuning ────────────────────────────────────────────────
    def tune(self, X, y, n_trials: int = 50, n_splits: int = 3,
             gap: int = EMBARGO_BARS) -> tuple[dict, float]:
        """
        Run an Optuna search scored by time-aware walk-forward CV AUC.
        X must have a DatetimeIndex. Returns (best_params, best_cv_auc).
        """
        cv = WalkForwardCV(n_splits=n_splits, gap=gap)
        print(f"\nOptuna tuning: {n_trials} trials, {n_splits}-fold walk-forward CV, "
              f"gap={gap} bars ...")
        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(lambda t: self._objective(t, X, y, cv),
                       n_trials=n_trials, show_progress_bar=False)
        print(f"Best CV AUC: {study.best_value:.4f}")
        print(f"Best params: {study.best_params}")
        return study.best_params, float(study.best_value)

    # ── Fitting ──────────────────────────────────────────────────────
    def fit(self, X, y, params: dict, feature_cols: list[str]):
        """Fit the final model with given (tuned) params."""
        self.feature_cols = list(feature_cols)
        self.model = xgb.XGBClassifier(**params, **base_params(y))
        self.model.fit(X[self.feature_cols], y, verbose=False)
        return self

    def evaluate(self, X, y, threshold: float = CONFIDENCE_THRESHOLD, verbose: bool = True) -> dict:
        """Out-of-sample classification metrics (see models/evaluation.py)."""
        prob = self.predict_proba(X)
        metrics = classification_metrics(y, prob, threshold=threshold)
        if verbose:
            print(format_classification_metrics(metrics))
        return metrics

    def train_with_split(self, X_train, y_train, X_test, y_test,
                         feature_cols, n_tune_trials: int = 50) -> dict:
        """
        Tune on the training period only, fit, and evaluate on the hold-out.
        Returns a dict with test metrics, best params and CV AUC.
        """
        print(f"Training rows: {len(X_train):,}   Test rows: {len(X_test):,}")
        best_params, cv_auc = self.tune(X_train[feature_cols], y_train, n_trials=n_tune_trials)
        self.fit(X_train, y_train, best_params, feature_cols)
        print("\nHold-out evaluation:")
        test_metrics = self.evaluate(X_test, y_test)
        return {"best_params": best_params, "cv_auc": cv_auc, "test": test_metrics}

    # ── Prediction ───────────────────────────────────────────────────
    def predict(self, X):
        """
        Return class probabilities [[prob_down, prob_up], …].
        Compatible with SignalGenerator.decide_trade().
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        if self.feature_cols is not None and isinstance(X, pd.DataFrame):
            X = X[self.feature_cols]
        return self.model.predict_proba(X)

    def predict_proba(self, X):
        """Return probability of the positive class (1-d array)."""
        return self.predict(X)[:, 1]

    # ── Persistence ──────────────────────────────────────────────────
    def save(self, metadata: dict | None = None):
        """Save trained model + feature list + training metadata to disk."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        if metadata is not None:
            self.metadata = metadata
        self.metadata.setdefault("saved_at", datetime.now(timezone.utc).isoformat())
        self.metadata.setdefault("xgboost_version", xgb.__version__)

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_cols': self.feature_cols,
                'metadata': self.metadata,
            }, f)
        print(f"Model saved to {self.model_path}")

    def load(self):
        """Load trained model + feature list from disk."""
        try:
            with open(self.model_path, 'rb') as f:
                data = pickle.load(f)
            self.model = data['model']
            self.feature_cols = data['feature_cols']
            self.metadata = data.get('metadata', {})
            print(f"Model loaded from {self.model_path}")
            return True
        except FileNotFoundError:
            print(f"Model file not found at {self.model_path}")
            return False

    # ── Feature importance ────────────────────────────────────────────
    def get_feature_importance(self, top_n: int = 10, importance_type: str = "gain"):
        """Return top-N features by importance (gain by default)."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        cols = self.feature_cols or list(scores)
        pairs = [(c, float(scores.get(c, 0.0))) for c in cols]
        total = sum(v for _, v in pairs) or 1.0
        pairs = [(c, v / total) for c, v in pairs]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return dict(pairs[:top_n])

    def feature_importance_df(self, top_n: int = 20) -> pd.DataFrame:
        """Return top-N features as a DataFrame (useful for plotting)."""
        imp = self.get_feature_importance(top_n)
        return pd.DataFrame(list(imp.items()), columns=["feature", "importance"])
