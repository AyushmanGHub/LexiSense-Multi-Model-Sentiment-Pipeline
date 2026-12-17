"""Dataset acquisition and local caching for LexiSense."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class DatasetSplits:
    """Container for train, validation, and test DataFrames."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _load_from_csv_dir(config: AppConfig, data_dir: Path) -> DatasetSplits:
    """Load train, validation, and test CSVs from a local directory."""
    splits: dict[str, pd.DataFrame] = {}
    for split_key, split_name in (
        ("train", config.dataset.train_split),
        ("validation", config.dataset.validation_split),
        ("test", config.dataset.test_split),
    ):
        csv_path = data_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected CSV split file not found: {csv_path}")
        splits[split_key] = pd.read_csv(csv_path)
    return DatasetSplits(**splits)


def load_dataset_splits(config: AppConfig, force_download: bool = False) -> DatasetSplits:
    """Load train, validation, and test splits according to config.dataset."""
    data_dir = config.data_path
    train_csv = data_dir / f"{config.dataset.train_split}.csv"
    val_csv = data_dir / f"{config.dataset.validation_split}.csv"
    test_csv = data_dir / f"{config.dataset.test_split}.csv"

    if config.dataset.source == "csv":
        logger.info("Loading dataset splits from local CSV directory: %s", data_dir)
        return _load_from_csv_dir(config, data_dir)

    if (
        not force_download
        and config.dataset.save_local
        and train_csv.exists()
        and val_csv.exists()
        and test_csv.exists()
    ):
        logger.info("Loading cached local CSV splits from %s", data_dir)
        return _load_from_csv_dir(config, data_dir)

    from datasets import load_dataset

    logger.info(
        "Downloading Hugging Face dataset '%s' (subset=%s)...",
        config.dataset.name,
        config.dataset.subset,
    )
    ds = load_dataset(config.dataset.name, config.dataset.subset)

    text_col = config.dataset.text_column
    label_col = config.dataset.label_column

    train_df = ds[config.dataset.train_split].to_pandas()[[text_col, label_col]]
    val_df = ds[config.dataset.validation_split].to_pandas()[[text_col, label_col]]
    test_df = ds[config.dataset.test_split].to_pandas()[[text_col, label_col]]

    if config.dataset.label_ids != list(range(len(config.dataset.label_ids))):
        id_remap = dict(enumerate(config.dataset.label_ids))
        for df in (train_df, val_df, test_df):
            df[label_col] = df[label_col].map(id_remap)

    if config.dataset.save_local:
        data_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)
        logger.info("Saved raw dataset splits to %s", data_dir)

    return DatasetSplits(train=train_df, validation=val_df, test=test_df)
