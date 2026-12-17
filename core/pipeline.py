"""End-to-end training and evaluation pipeline CLI for LexiSense."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from core.config import AppConfig, load_config
from core.data_loader import load_dataset_splits
from core.data_validation import validate_and_summarize
from core.evaluate import evaluate_model
from core.predict import load_metadata
from core.train import train_and_select_model


def configure_logging(config: AppConfig) -> None:
    """Configure console (and optional file) logging."""
    level = getattr(logging, config.logging.level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if config.logging.save_logs:
        log_file = config.log_path / "training.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def run_pipeline(
    config_path: str | Path = "config.toml",
    retrain_override: bool | None = None,
) -> dict[str, Any]:
    """Execute the ML pipeline, reusing existing trained model when retrain=False."""
    config = load_config(config_path)
    configure_logging(config)
    logger = logging.getLogger(__name__)

    should_retrain = config.training.retrain if retrain_override is None else retrain_override
    model_file = config.model_path / "sentiment_pipeline.pkl"
    comparison_file = config.reports_path / "model_comparison.csv"

    logger.info("Starting %s v%s", config.project.name, config.project.version)
    splits = load_dataset_splits(config)
    dataset_summary = validate_and_summarize(splits, config, save_report=True)

    retrained = bool(should_retrain or not model_file.exists())
    if not retrained:
        logger.info("retrain=false and trained model exists at %s — skipping training.", model_file)
        pipeline = joblib.load(model_file)
        metadata = load_metadata(config.model_path / "model_metadata.json", config_path=config_path)
        comparison_df = pd.read_csv(comparison_file) if comparison_file.exists() else None
        eval_results = evaluate_model(pipeline, splits, config, comparison_df=comparison_df)
    else:
        pipeline, comparison_df, metadata, trained_models = train_and_select_model(splits, config)
        eval_results = evaluate_model(
            pipeline,
            splits,
            config,
            comparison_df=comparison_df,
            trained_models=trained_models,
        )

    summary = {
        "project": config.project.name,
        "version": config.project.version,
        "random_seed": config.project.random_seed,
        "algorithm": metadata.get("algorithm", config.model.algorithm),
        "feature_method": metadata.get("feature_method", config.features.method),
        "retrained": retrained,
        "dataset_splits": {
            split: stats["rows"] for split, stats in dataset_summary["splits"].items()
        },
        "validation_metrics": metadata.get("validation_metrics", {}),
        "test_metrics": eval_results["metrics"],
        "model_path": str(model_file),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = config.reports_path / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Pipeline completed successfully. Summary saved to %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the LexiSense training and evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.toml",
        help="Path to TOML configuration file (default: config.toml).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        default=None,
        help="Force model retraining even if retrain = false in config.toml.",
    )
    args = parser.parse_args()
    summary = run_pipeline(args.config, retrain_override=args.retrain)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
