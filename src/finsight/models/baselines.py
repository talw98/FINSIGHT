"""Classical ML baselines: Majority Classifier, Logistic Regression, and LightGBM."""

from __future__ import annotations

import inspect
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MajorityBaseline:
    """Naive baseline predicting the training split positive prior probability."""

    def __init__(self) -> None:
        self.positive_prior_: float = 0.5
        self.majority_class_: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> MajorityBaseline:
        del X
        y_arr = np.asarray(y, dtype=np.int64)
        if y_arr.size == 0:
            raise ValueError("Cannot fit MajorityBaseline on empty labels")
        self.positive_prior_ = float(np.mean(y_arr))
        self.majority_class_ = 1 if self.positive_prior_ >= 0.5 else 0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_samples = int(np.asarray(X).shape[0])
        p1 = np.full(n_samples, self.positive_prior_, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])

    @property
    def num_parameters(self) -> int:
        return 1


class LogisticRegressionBaseline:
    """Standardized L2-regularized Logistic Regression on engineered window features."""

    def __init__(self, c_reg: float = 0.5, seed: int = 42) -> None:
        self.c_reg = c_reg
        self.seed = seed
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegressionBaseline:
        self.pipeline.fit(X_train, y_train)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs: np.ndarray = self.pipeline.predict_proba(X)
        return probs

    @property
    def num_parameters(self) -> int:
        clf = self.pipeline.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return 0
        return int(clf.coef_.size + clf.intercept_.size)


class LightGBMBaseline:
    """Regularized LightGBM classifier with validation early stopping."""

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        min_child_samples: int = 30,
        early_stopping_rounds: int = 30,
    ) -> None:
        self.early_stopping_rounds = early_stopping_rounds
        self.model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> LightGBMBaseline:
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            sig = inspect.signature(self.model.fit)
            if "eval_X" in sig.parameters:
                fit_kwargs["eval_X"] = (X_val,)
                fit_kwargs["eval_y"] = (y_val,)
            else:
                fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)
            ]
        self.model.fit(X_train, y_train, **fit_kwargs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X), dtype=np.float64)

    @property
    def num_parameters(self) -> int:
        booster = getattr(self.model, "_Booster", None)
        if booster is None:
            return 0
        dump = booster.dump_model()
        trees = dump.get("tree_info", [])
        return int(sum(int(t.get("num_leaves", 0)) for t in trees))
