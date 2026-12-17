"""Model building, training, comparison, and persistence."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from core.config import AppConfig
from core.data_loader import DatasetSplits
from core.features import build_vectorizer
from core.preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

SUPPORTED_ALGORITHMS = (
    "logistic_regression",
    "naive_bayes",
    "svm",
    "random_forest",
    "xgboost",
    "neural_network",
)


class ZeroIndexedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper so XGBClassifier accepts non-0-indexed labels like [-1, 0, 1]."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "ZeroIndexedXGBClassifier":
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        self._to_zero = {int(c): idx for idx, c in enumerate(self.classes_)}
        self._from_zero = {idx: int(c) for idx, c in enumerate(self.classes_)}
        y_mapped = np.array([self._to_zero[int(v)] for v in y_arr], dtype=int)
        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.estimator_.fit(X, y_mapped)
        return self

    def predict(self, X: Any) -> np.ndarray:
        preds = self.estimator_.predict(X)
        return np.array([self._from_zero[int(p)] for p in preds], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)


def build_classifier(algorithm: str, config: AppConfig) -> Any:
    """Instantiate a scikit-learn classifier from config for the given algorithm."""
    seed = config.project.random_seed

    if algorithm == "logistic_regression":
        lr_cfg = config.model.logistic_regression
        return LogisticRegression(
            C=lr_cfg.C,
            max_iter=lr_cfg.max_iter,
            class_weight=lr_cfg.class_weight,
            solver=lr_cfg.solver,
            random_state=seed,
        )

    if algorithm == "naive_bayes":
        nb_cfg = config.model.naive_bayes
        return MultinomialNB(alpha=nb_cfg.alpha)

    if algorithm == "svm":
        svm_cfg = config.model.svm
        base_svc = LinearSVC(
            C=svm_cfg.C,
            class_weight=svm_cfg.class_weight,
            random_state=seed,
        )
        return CalibratedClassifierCV(estimator=base_svc, cv=3)

    if algorithm == "random_forest":
        rf_cfg = config.model.random_forest
        return RandomForestClassifier(
            n_estimators=rf_cfg.n_estimators,
            max_depth=rf_cfg.max_depth,
            class_weight=rf_cfg.class_weight,
            random_state=seed,
            n_jobs=-1,
        )

    if algorithm == "xgboost":
        xgb_cfg = config.model.xgboost
        return ZeroIndexedXGBClassifier(
            n_estimators=xgb_cfg.n_estimators,
            max_depth=xgb_cfg.max_depth,
            learning_rate=xgb_cfg.learning_rate,
            random_state=seed,
        )

    if algorithm == "neural_network":
        nn_cfg = config.model.neural_network
        return MLPClassifier(
            hidden_layer_sizes=tuple(nn_cfg.hidden_layer_sizes),
            max_iter=nn_cfg.max_iter,
            early_stopping=nn_cfg.early_stopping,
            batch_size=nn_cfg.batch_size,
            random_state=seed,
        )

    raise ValueError(
        f"Unsupported model algorithm '{algorithm}'. Supported: {SUPPORTED_ALGORITHMS}"
    )


def build_pipeline(config: AppConfig, algorithm: str | None = None) -> Pipeline:
    """Build an end-to-end sklearn Pipeline (preprocessing + features + classifier)."""
    algo = algorithm or config.model.algorithm
    return Pipeline(
        steps=[
            ("preprocess", TextPreprocessor(config.preprocessing.model_dump())),
            ("vectorizer", build_vectorizer(config.features)),
            ("classifier", build_classifier(algo, config)),
        ]
    )


def _compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
    }


def _tune_pipeline(pipeline: Pipeline, X_train: Any, y_train: Any, config: AppConfig) -> Pipeline:
    algo = config.model.algorithm
    if algo == "logistic_regression":
        param_grid = {"classifier__C": [0.5, 1.0, 2.0]}
    elif algo == "naive_bayes":
        param_grid = {"classifier__alpha": [0.1, 0.5, 1.0]}
    elif algo == "svm":
        param_grid = {"classifier__estimator__C": [0.5, 1.0, 2.0]}
    else:
        return pipeline

    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=min(config.training.cv_folds, 3),
        scoring=config.training.scoring,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    logger.info("Best tuned params for %s: %s", algo, search.best_params_)
    return search.best_estimator_


def train_and_select_model(
    splits: DatasetSplits,
    config: AppConfig,
) -> tuple[Pipeline, pd.DataFrame, dict[str, Any], dict[str, Pipeline]]:
    """Train candidate models, compare on validation set, and persist configured model."""
    text_col = config.dataset.text_column
    label_col = config.dataset.label_column

    X_train = splits.train[text_col].astype(str).tolist()
    y_train = splits.train[label_col].astype(int).tolist()
    X_val = splits.validation[text_col].astype(str).tolist()
    y_val = splits.validation[label_col].astype(int).tolist()

    comparison_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    for algo in SUPPORTED_ALGORITHMS:
        start_time = time.perf_counter()
        pipe = build_pipeline(config, algorithm=algo)

        if config.training.tune_hyperparameters and algo == config.model.algorithm:
            pipe = _tune_pipeline(pipe, X_train, y_train, config)
        else:
            pipe.fit(X_train, y_train)

        train_seconds = round(time.perf_counter() - start_time, 3)
        val_preds = pipe.predict(X_val)
        metrics = _compute_metrics(y_val, val_preds)

        cv_mean = None
        if config.training.cross_validation and algo == config.model.algorithm:
            cv_scores = cross_val_score(
                build_pipeline(config, algorithm=algo),
                X_train,
                y_train,
                cv=config.training.cv_folds,
                scoring=config.training.scoring,
                n_jobs=-1,
            )
            cv_mean = round(float(cv_scores.mean()), 4)

        row = {
            "algorithm": algo,
            "feature_method": config.features.method,
            **metrics,
            "cv_score_mean": cv_mean,
            "train_time_sec": train_seconds,
            "selected": algo == config.model.algorithm,
        }
        comparison_rows.append(row)
        trained_models[algo] = pipe
        logger.info(
            "Model=%s | val_f1_macro=%.4f | val_acc=%.4f | time=%.2fs",
            algo,
            metrics["f1_macro"],
            metrics["accuracy"],
            train_seconds,
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="f1_macro", ascending=False
    )
    comparison_path: Path = config.reports_path / "model_comparison.csv"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Saved model comparison to %s", comparison_path)

    selected_algo = config.model.algorithm
    selected_pipeline = trained_models[selected_algo]
    selected_row = next(r for r in comparison_rows if r["algorithm"] == selected_algo)

    model_file = config.model_path / "sentiment_pipeline.pkl"
    config.model_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, model_file)
    logger.info("Saved trained pipeline to %s", model_file)

    metadata: dict[str, Any] = {
        "project": config.project.name,
        "version": config.project.version,
        "algorithm": selected_algo,
        "feature_method": config.features.method,
        "label_ids": config.dataset.label_ids,
        "labels": config.dataset.labels,
        "dataset": {
            "source": config.dataset.source,
            "name": config.dataset.name,
            "subset": config.dataset.subset,
        },
        "random_seed": config.project.random_seed,
        "validation_metrics": selected_row,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    metadata_file = config.model_path / "model_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model metadata to %s", metadata_file)

    return selected_pipeline, comparison_df, metadata, trained_models
