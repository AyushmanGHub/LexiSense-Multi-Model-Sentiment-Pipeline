"""Tests for dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.config import load_config
from core.data_loader import DatasetSplits, load_dataset_splits
from core.data_validation import DataValidationError, validate_and_summarize, validate_split


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "I love this so much!",
                "It is okay, nothing special.",
                "Terrible experience, very disappointed.",
            ],
            "label": [1, 0, -1],
        }
    )


def test_validate_split_success() -> None:
    df = _make_sample_df()
    stats = validate_split(
        df, "train", "text", "label", ["Negative", "Neutral", "Positive"], label_ids=[-1, 0, 1]
    )
    assert stats["rows"] == 3
    assert stats["missing_text"] == 0
    assert stats["class_distribution"] == {"Negative": 1, "Neutral": 1, "Positive": 1}


def test_validate_split_missing_column_raises() -> None:
    df = pd.DataFrame({"tweet": ["hi"], "label": [0]})
    with pytest.raises(DataValidationError, match="missing required columns"):
        validate_split(
            df, "train", "text", "label", ["Negative", "Neutral", "Positive"], label_ids=[-1, 0, 1]
        )


def test_validate_split_invalid_label_raises() -> None:
    df = pd.DataFrame({"text": ["hello"], "label": [99]})
    with pytest.raises(DataValidationError, match="unexpected label IDs"):
        validate_split(
            df, "train", "text", "label", ["Negative", "Neutral", "Positive"], label_ids=[-1, 0, 1]
        )


def test_validate_and_summarize_writes_report(tmp_path: Path) -> None:
    cfg_text = Path("config.toml").read_text(encoding="utf-8")
    (tmp_path / "config.toml").write_text(cfg_text, encoding="utf-8")
    cfg = load_config(tmp_path / "config.toml", root_dir=tmp_path)

    df = _make_sample_df()
    splits = DatasetSplits(train=df, validation=df.copy(), test=df.copy())
    summary = validate_and_summarize(splits, cfg, save_report=True)

    report_path = cfg.reports_path / "dataset_summary.json"
    assert report_path.exists()
    assert summary["splits"]["train"]["rows"] == 3


def test_load_dataset_splits_from_local_csv(tmp_path: Path) -> None:
    cfg_text = Path("config.toml").read_text(encoding="utf-8").replace(
        'source = "huggingface"', 'source = "csv"'
    )
    (tmp_path / "config.toml").write_text(cfg_text, encoding="utf-8")
    cfg = load_config(tmp_path / "config.toml", root_dir=tmp_path)

    df = _make_sample_df()
    for split_name in ("train", "validation", "test"):
        df.to_csv(cfg.data_path / f"{split_name}.csv", index=False)

    loaded = load_dataset_splits(cfg)
    assert len(loaded.train) == 3
    assert len(loaded.validation) == 3
    assert len(loaded.test) == 3
