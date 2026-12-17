"""Configuration loading, validation, seed setting, and directory setup."""

from __future__ import annotations

import argparse
import json
import os
import random
import tomllib
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(ValueError):
    """Raised when the configuration file is missing, malformed, or invalid."""


class ProjectConfig(BaseModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    random_seed: int = Field(ge=0)
    plots_dir: str = Field(default="plots", min_length=1)
    reports_dir: str = Field(default="reports", min_length=1)
    model_dir: str = Field(default="models", min_length=1)


class DatasetConfig(BaseModel):
    source: Literal["huggingface", "csv"]
    name: str = Field(min_length=1)
    subset: str | None = None
    train_split: str = Field(min_length=1)
    validation_split: str = Field(min_length=1)
    test_split: str = Field(min_length=1)
    text_column: str = Field(min_length=1)
    label_column: str = Field(min_length=1)
    label_ids: list[int] = Field(default_factory=lambda: [-1, 0, 1], min_length=2)
    labels: list[str] = Field(min_length=2)
    save_local: bool = True
    data_dir: str = Field(min_length=1)


class PreprocessingConfig(BaseModel):
    lowercase: bool = True
    remove_urls: bool = True
    remove_html: bool = True
    remove_mentions: bool = False
    remove_hashtags: bool = False
    remove_punctuation: bool = False
    remove_stopwords: bool = False
    preserve_negation: bool = True
    handle_emojis: bool = True
    min_token_length: int = Field(default=1, ge=1)


class TfidfConfig(BaseModel):
    max_features: int = Field(default=30000, ge=1)
    ngram_range: list[int] = Field(default_factory=lambda: [1, 2])
    min_df: int = Field(default=2, ge=1)
    max_df: float = Field(default=0.95, gt=0.0, le=1.0)
    sublinear_tf: bool = True
    use_idf: bool = True

    @field_validator("ngram_range")
    @classmethod
    def validate_ngram_range(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or value[0] < 1 or value[1] < value[0]:
            raise ValueError(
                "ngram_range must be a 2-element list [min_n, max_n] with 1 <= min_n <= max_n."
            )
        return value


class BowConfig(BaseModel):
    max_features: int = Field(default=30000, ge=1)
    ngram_range: list[int] = Field(default_factory=lambda: [1, 2])
    min_df: int = Field(default=2, ge=1)
    max_df: float = Field(default=0.95, gt=0.0, le=1.0)

    @field_validator("ngram_range")
    @classmethod
    def validate_ngram_range(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or value[0] < 1 or value[1] < value[0]:
            raise ValueError(
                "ngram_range must be a 2-element list [min_n, max_n] with 1 <= min_n <= max_n."
            )
        return value


class FeaturesConfig(BaseModel):
    method: Literal["tfidf", "bow"] = "tfidf"
    tfidf: TfidfConfig = Field(default_factory=TfidfConfig)
    bow: BowConfig = Field(default_factory=BowConfig)


class LogisticRegressionConfig(BaseModel):
    C: float = Field(default=1.0, gt=0.0)
    max_iter: int = Field(default=1000, ge=1)
    class_weight: Literal["balanced"] | None = "balanced"
    solver: Literal["lbfgs", "liblinear", "saga", "newton-cg"] = "lbfgs"


class NaiveBayesConfig(BaseModel):
    alpha: float = Field(default=1.0, ge=0.0)


class SvmConfig(BaseModel):
    C: float = Field(default=1.0, gt=0.0)
    class_weight: Literal["balanced"] | None = "balanced"


class RandomForestConfig(BaseModel):
    n_estimators: int = Field(default=100, ge=1)
    max_depth: int | None = Field(default=30, ge=1)
    class_weight: Literal["balanced"] | None = "balanced"


class XgboostConfig(BaseModel):
    n_estimators: int = Field(default=100, ge=1)
    max_depth: int = Field(default=6, ge=1)
    learning_rate: float = Field(default=0.1, gt=0.0)


class NeuralNetworkConfig(BaseModel):
    hidden_layer_sizes: list[int] = Field(default_factory=lambda: [64, 32], min_length=1)
    max_iter: int = Field(default=20, ge=1)
    early_stopping: bool = True
    batch_size: int = Field(default=256, ge=1)


class ModelConfig(BaseModel):
    algorithm: Literal[
        "logistic_regression",
        "naive_bayes",
        "svm",
        "random_forest",
        "xgboost",
        "neural_network",
    ] = "logistic_regression"
    logistic_regression: LogisticRegressionConfig = Field(default_factory=LogisticRegressionConfig)
    naive_bayes: NaiveBayesConfig = Field(default_factory=NaiveBayesConfig)
    svm: SvmConfig = Field(default_factory=SvmConfig)
    random_forest: RandomForestConfig = Field(default_factory=RandomForestConfig)
    xgboost: XgboostConfig = Field(default_factory=XgboostConfig)
    neural_network: NeuralNetworkConfig = Field(default_factory=NeuralNetworkConfig)


class TrainingConfig(BaseModel):
    retrain: bool = False
    cross_validation: bool = True
    cv_folds: int = Field(default=5, ge=2)
    tune_hyperparameters: bool = False
    scoring: Literal["f1_macro", "accuracy", "f1_weighted"] = "f1_macro"
    model_selection: Literal["validation", "cv"] = "validation"


class EvaluationConfig(BaseModel):
    metrics: list[Literal["accuracy", "precision", "recall", "f1", "f1_macro"]] = Field(
        default_factory=lambda: ["accuracy", "precision", "recall", "f1", "f1_macro"]
    )
    save_confusion_matrix: bool = True
    save_classification_report: bool = True
    save_misclassified_samples: bool = True


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8501, ge=1, le=65535)
    theme: Literal["dark", "light"] = "dark"
    enable_batch_prediction: bool = True
    enable_prediction_history: bool = True
    enable_csv_download: bool = True


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    save_logs: bool = False
    log_dir: str = "logs"


class AppConfig(BaseModel):
    project: ProjectConfig
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    features: FeaturesConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    dashboard: DashboardConfig
    logging: LoggingConfig

    root_dir: Path = REPO_ROOT

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "AppConfig":
        if self.dataset.source == "huggingface" and not self.dataset.name.strip():
            raise ValueError("dataset.name must be specified when dataset.source is 'huggingface'.")
        return self

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        """Resolve a path relative to the repository root."""
        path = Path(relative_or_absolute)
        if path.is_absolute():
            return path
        return (self.root_dir / path).resolve()

    @property
    def plots_path(self) -> Path:
        return self.resolve_path(self.project.plots_dir)

    @property
    def reports_path(self) -> Path:
        return self.resolve_path(self.project.reports_dir)

    @property
    def model_path(self) -> Path:
        return self.resolve_path(self.project.model_dir)

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.dataset.data_dir)

    @property
    def log_path(self) -> Path:
        return self.resolve_path(self.logging.log_dir)


REQUIRED_SECTIONS = (
    "project",
    "dataset",
    "preprocessing",
    "features",
    "model",
    "training",
    "evaluation",
    "dashboard",
    "logging",
)


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds across Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_directories(config: AppConfig) -> None:
    """Create all required plots, reports, model, and data directories."""
    directories = [
        config.plots_path,
        config.reports_path,
        config.model_path,
        config.data_path,
    ]
    if config.logging.save_logs:
        directories.append(config.log_path)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def load_config(
    config_path: str | Path = "config.toml",
    root_dir: Path | None = None,
    create_dirs: bool = True,
    apply_seed: bool = True,
) -> AppConfig:
    """Load, validate, and initialize configuration from a TOML file."""
    base_dir = (root_dir or REPO_ROOT).resolve()
    resolved_config = Path(config_path)
    if not resolved_config.is_absolute():
        resolved_config = (base_dir / resolved_config).resolve()

    if not resolved_config.exists():
        raise ConfigurationError(f"Configuration file not found: {resolved_config}")

    try:
        with resolved_config.open("rb") as f:
            raw_data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"Invalid TOML syntax in {resolved_config}: {exc}") from exc

    missing_sections = [sec for sec in REQUIRED_SECTIONS if sec not in raw_data]
    if missing_sections:
        raise ConfigurationError(
            f"Missing required configuration section(s): {', '.join(missing_sections)}"
        )

    raw_data["root_dir"] = base_dir
    try:
        config = AppConfig(**raw_data)
    except ValidationError as exc:
        raise ConfigurationError(f"Configuration validation failed:\n{exc}") from exc

    if apply_seed:
        set_global_seed(config.project.random_seed)
    if create_dirs:
        ensure_directories(config)

    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and display project configuration.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.toml",
        help="Path to the TOML configuration file (default: config.toml).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    effective = cfg.model_dump(mode="json")
    effective["resolved_paths"] = {
        "root_dir": str(cfg.root_dir),
        "plots_dir": str(cfg.plots_path),
        "reports_dir": str(cfg.reports_path),
        "model_dir": str(cfg.model_path),
        "data_dir": str(cfg.data_path),
    }
    print(json.dumps(effective, indent=2))


if __name__ == "__main__":
    main()
