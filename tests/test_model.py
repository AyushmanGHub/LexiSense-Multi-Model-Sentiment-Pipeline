"""Tests for model building, training, evaluation, and prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.config import load_config
from core.data_loader import DatasetSplits
from core.evaluate import evaluate_model
from core.predict import get_probabilities, predict_batch, predict_sentiment
from core.train import build_pipeline, train_and_select_model


def _make_mini_splits() -> DatasetSplits:
    rows = [
        ("I love this amazing product!", 1),
        ("Best day ever, so happy!", 1),
        ("Fantastic quality and great service.", 1),
        ("It is okay, average experience.", 0),
        ("Nothing special, just normal.", 0),
        ("The package arrived on Tuesday.", 0),
        ("Terrible, worst experience ever.", -1),
        ("I hate this, completely broken.", -1),
        ("Very disappointed and angry.", -1),
    ]
    train_df = pd.DataFrame(rows * 3, columns=["text", "label"])
    val_df = pd.DataFrame(rows, columns=["text", "label"])
    test_df = pd.DataFrame(rows, columns=["text", "label"])
    return DatasetSplits(train=train_df, validation=val_df, test=test_df)


@pytest.mark.parametrize(
    "algorithm",
    [
        "logistic_regression",
        "naive_bayes",
        "svm",
        "random_forest",
        "xgboost",
        "neural_network",
    ],
)
def test_build_and_fit_all_algorithms(tmp_path: Path, algorithm: str) -> None:
    cfg_text = Path("config.toml").read_text(encoding="utf-8").replace(
        'algorithm = "logistic_regression"', f'algorithm = "{algorithm}"'
    )
    cfg_text = cfg_text.replace("min_df = 2", "min_df = 1")
    (tmp_path / "config.toml").write_text(cfg_text, encoding="utf-8")
    cfg = load_config(tmp_path / "config.toml", root_dir=tmp_path)

    splits = _make_mini_splits()
    pipe = build_pipeline(cfg)
    pipe.fit(splits.train["text"].tolist(), splits.train["label"].tolist())

    res = predict_sentiment("I love this product!", model=pipe, labels=cfg.dataset.labels)
    assert res["sentiment"] in cfg.dataset.labels
    assert set(res["probabilities"].keys()) == set(cfg.dataset.labels)
    assert abs(sum(res["probabilities"].values()) - 1.0) < 0.02

    probs = get_probabilities("Terrible service", model=pipe, labels=cfg.dataset.labels)
    assert set(probs.keys()) == set(cfg.dataset.labels)

    batch = predict_batch(["Great!", "Awful!"], model=pipe, labels=cfg.dataset.labels)
    assert len(batch) == 2


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    cfg_text = (
        Path("config.toml")
        .read_text(encoding="utf-8")
        .replace("min_df = 2", "min_df = 1")
        .replace("cross_validation = true", "cross_validation = false")
    )
    (tmp_path / "config.toml").write_text(cfg_text, encoding="utf-8")
    cfg = load_config(tmp_path / "config.toml", root_dir=tmp_path)

    splits = _make_mini_splits()
    pipeline, comparison_df, metadata, trained_models = train_and_select_model(splits, cfg)
    assert (cfg.model_path / "sentiment_pipeline.pkl").exists()
    assert (cfg.model_path / "model_metadata.json").exists()
    assert (cfg.reports_path / "model_comparison.csv").exists()
    assert len(comparison_df) == 6
    assert metadata["algorithm"] == "logistic_regression"

    eval_res = evaluate_model(
        pipeline, splits, cfg, comparison_df=comparison_df, trained_models=trained_models
    )
    assert "accuracy" in eval_res["metrics"]
    assert (cfg.reports_path / "classification_report.json").exists()
    assert (cfg.plots_path / "confusion_matrix.png").exists()
    assert (cfg.plots_path / "test_metrics_comparison.png").exists()
    assert (cfg.plots_path / "confusion_matrices_all_models.png").exists()
