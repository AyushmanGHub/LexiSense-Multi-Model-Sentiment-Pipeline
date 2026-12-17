"""Dataset validation and summary reporting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import AppConfig
from core.data_loader import DatasetSplits

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when dataset validation fails critical schema or label checks."""


def validate_split(
    df: pd.DataFrame,
    split_name: str,
    text_column: str,
    label_column: str,
    expected_labels: list[str],
    label_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Validate a single dataset split and return summary statistics."""
    if text_column not in df.columns or label_column not in df.columns:
        raise DataValidationError(
            f"Split '{split_name}' is missing required columns "
            f"('{text_column}', '{label_column}'). Found: {list(df.columns)}"
        )

    if df.empty:
        raise DataValidationError(f"Split '{split_name}' is empty.")

    missing_text = int(df[text_column].isna().sum())
    missing_label = int(df[label_column].isna().sum())
    if missing_text > 0 or missing_label > 0:
        raise DataValidationError(
            f"Split '{split_name}' contains missing values: "
            f"{text_column}={missing_text}, {label_column}={missing_label}."
        )

    empty_text = int((df[text_column].astype(str).str.strip() == "").sum())
    duplicate_rows = int(df.duplicated(subset=[text_column, label_column]).sum())
    duplicate_texts = int(df.duplicated(subset=[text_column]).sum())

    resolved_ids = label_ids if label_ids is not None else list(range(len(expected_labels)))
    label_map = dict(zip(resolved_ids, expected_labels))
    valid_label_ids = set(resolved_ids)
    unique_labels = set(df[label_column].unique().tolist())
    invalid_labels = unique_labels - valid_label_ids
    if invalid_labels:
        raise DataValidationError(
            f"Split '{split_name}' contains unexpected label IDs {sorted(invalid_labels)}. "
            f"Expected subset of {sorted(valid_label_ids)}."
        )

    class_counts = {
        label_map[int(label_id)]: int(count)
        for label_id, count in df[label_column].value_counts().sort_index().items()
    }

    text_lengths = df[text_column].astype(str).str.len()
    word_counts = df[text_column].astype(str).str.split().str.len()

    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_text": missing_text,
        "missing_label": missing_label,
        "empty_text": empty_text,
        "duplicate_rows": duplicate_rows,
        "duplicate_texts": duplicate_texts,
        "class_distribution": class_counts,
        "avg_char_length": round(float(text_lengths.mean()), 2),
        "avg_word_count": round(float(word_counts.mean()), 2),
    }


def validate_and_summarize(
    splits: DatasetSplits,
    config: AppConfig,
    save_report: bool = True,
) -> dict[str, Any]:
    """Validate all dataset splits and optionally write dataset_summary.json."""
    text_col = config.dataset.text_column
    label_col = config.dataset.label_column
    labels = config.dataset.labels
    label_ids = config.dataset.label_ids

    summary: dict[str, Any] = {
        "dataset": {
            "source": config.dataset.source,
            "name": config.dataset.name,
            "subset": config.dataset.subset,
            "label_ids": label_ids,
            "labels": labels,
        },
        "splits": {
            "train": validate_split(splits.train, "train", text_col, label_col, labels, label_ids),
            "validation": validate_split(
                splits.validation, "validation", text_col, label_col, labels, label_ids
            ),
            "test": validate_split(splits.test, "test", text_col, label_col, labels, label_ids),
        },
    }

    if save_report:
        report_path: Path = config.reports_path / "dataset_summary.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved dataset summary to %s", report_path)

    return summary
