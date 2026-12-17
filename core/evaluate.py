"""Final model evaluation, visualization, error analysis, and explainability."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from core.config import AppConfig
from core.data_loader import DatasetSplits

logger = logging.getLogger(__name__)


def _extract_top_features(
    pipeline: Pipeline, labels: list[str], top_n: int = 15
) -> dict[str, list[dict[str, Any]]]:
    """Extract top influential n-grams per class for linear / Naive Bayes models."""
    vectorizer = pipeline.named_steps.get("vectorizer")
    classifier = pipeline.named_steps.get("classifier")
    if vectorizer is None or classifier is None:
        return {}

    feature_names = vectorizer.get_feature_names_out()

    if hasattr(classifier, "calibrated_classifiers_") and classifier.calibrated_classifiers_:
        coefs = np.mean(
            [cc.estimator.coef_ for cc in classifier.calibrated_classifiers_], axis=0
        )
    elif hasattr(classifier, "coef_"):
        coefs = classifier.coef_
    elif hasattr(classifier, "feature_log_prob_"):
        coefs = classifier.feature_log_prob_
    else:
        return {}

    result: dict[str, list[dict[str, Any]]] = {}
    for idx, label in enumerate(labels):
        if idx >= coefs.shape[0]:
            continue
        top_indices = np.argsort(coefs[idx])[::-1][:top_n]
        result[label] = [
            {"term": str(feature_names[i]), "weight": round(float(coefs[idx][i]), 4)}
            for i in top_indices
        ]
    return result


def _plot_all_models_test_evaluation(
    trained_models: dict[str, Pipeline],
    X_test: list[str],
    y_test: list[int],
    labels: list[str],
    label_ids: list[int],
    config: AppConfig,
) -> pd.DataFrame:
    """Evaluate all trained models on the test split and save comparison figures."""
    test_rows: list[dict[str, Any]] = []
    cms: dict[str, np.ndarray] = {}

    for algo, model in trained_models.items():
        preds = model.predict(X_test)
        test_rows.append(
            {
                "algorithm": algo,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision_macro": round(
                    float(precision_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "recall_macro": round(
                    float(recall_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "f1_macro": round(
                    float(f1_score(y_test, preds, average="macro", zero_division=0)), 4
                ),
                "f1_weighted": round(
                    float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4
                ),
            }
        )
        cms[algo] = confusion_matrix(y_test, preds, labels=label_ids)

    test_df = pd.DataFrame(test_rows)
    csv_path = config.reports_path / "test_model_comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(csv_path, index=False)
    logger.info("Saved test model comparison to %s", csv_path)

    metric_specs = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision (Macro)"),
        ("recall_macro", "Recall (Macro)"),
        ("f1_macro", "F1 Score (Macro)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    palette = ["#6366f1", "#22c55e", "#f59e0b", "#ec4899", "#06b6d4", "#8b5cf6"]
    for ax, (col, title) in zip(axes.flat, metric_specs):
        bars = ax.bar(test_df["algorithm"], test_df[col], color=palette[: len(test_df)])
        ax.set_title(f"Test {title}")
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=20)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    plt.suptitle("Test Set Performance Comparison Across All Models", fontsize=13)
    plt.tight_layout()
    metrics_fig_path = config.plots_path / "test_metrics_comparison.png"
    metrics_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(metrics_fig_path, dpi=150)
    plt.close(fig)
    logger.info("Saved test metrics comparison figure to %s", metrics_fig_path)

    n_models = len(cms)
    ncols = min(3, n_models)
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (algo, cm) in zip(axes_flat, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(algo)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes_flat[n_models:]:
        ax.axis("off")
    plt.suptitle("Test Set Confusion Matrices — All Models", fontsize=13)
    plt.tight_layout()
    cm_all_path = config.plots_path / "confusion_matrices_all_models.png"
    fig.savefig(cm_all_path, dpi=150)
    plt.close(fig)
    logger.info("Saved all-models confusion matrices figure to %s", cm_all_path)

    return test_df


def evaluate_model(
    pipeline: Pipeline,
    splits: DatasetSplits,
    config: AppConfig,
    comparison_df: pd.DataFrame | None = None,
    trained_models: dict[str, Pipeline] | None = None,
) -> dict[str, Any]:
    """Evaluate the selected model on the test split and save evaluation artifacts."""
    text_col = config.dataset.text_column
    label_col = config.dataset.label_column
    labels = config.dataset.labels
    label_ids = config.dataset.label_ids
    label_map = dict(zip(label_ids, labels))

    X_test = splits.test[text_col].astype(str).tolist()
    y_test = splits.test[label_col].astype(int).tolist()
    y_pred = pipeline.predict(X_test)

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
    }

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=label_ids,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    if config.evaluation.save_classification_report:
        report_path = config.reports_path / "classification_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary_metrics": metrics, "per_class_report": report_dict}
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved classification report to %s", report_path)

    if config.evaluation.save_confusion_matrix:
        cm = confusion_matrix(y_test, y_pred, labels=label_ids)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix ({config.model.algorithm})")
        plt.tight_layout()
        cm_path = config.plots_path / "confusion_matrix.png"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        logger.info("Saved confusion matrix figure to %s", cm_path)

    if comparison_df is not None and not comparison_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        melted = comparison_df.melt(
            id_vars=["algorithm"],
            value_vars=["accuracy", "f1_macro"],
            var_name="metric",
            value_name="score",
        )
        sns.barplot(data=melted, x="algorithm", y="score", hue="metric", ax=ax)
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=20)
        ax.set_title("Validation Model Comparison")
        plt.tight_layout()
        comp_fig_path = config.plots_path / "model_comparison.png"
        comp_fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(comp_fig_path, dpi=150)
        plt.close(fig)

    if config.evaluation.save_misclassified_samples:
        misclassified = [
            {
                "text": text,
                "actual_label": label_map.get(int(actual), str(actual)),
                "predicted_label": label_map.get(int(pred), str(pred)),
            }
            for text, actual, pred in zip(X_test, y_test, y_pred)
            if int(actual) != int(pred)
        ]
        misc_df = pd.DataFrame(misclassified[:500])
        misc_path = config.reports_path / "misclassified_samples.csv"
        misc_path.parent.mkdir(parents=True, exist_ok=True)
        misc_df.to_csv(misc_path, index=False)
        logger.info("Saved misclassified samples to %s", misc_path)

    top_features = _extract_top_features(pipeline, labels)
    if top_features:
        feat_path: Path = config.reports_path / "top_features.json"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        feat_path.write_text(json.dumps(top_features, indent=2), encoding="utf-8")

    test_comparison_df = None
    if trained_models:
        test_comparison_df = _plot_all_models_test_evaluation(
            trained_models, X_test, y_test, labels, label_ids, config
        )

    return {
        "metrics": metrics,
        "classification_report": report_dict,
        "test_model_comparison": (
            test_comparison_df.to_dict(orient="records") if test_comparison_df is not None else []
        ),
    }
