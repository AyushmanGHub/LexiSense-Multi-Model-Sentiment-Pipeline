"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import ConfigurationError, load_config


def test_load_valid_default_config(tmp_path: Path) -> None:
    """Default repository config.toml loads cleanly and resolves paths."""
    cfg = load_config("config.toml", create_dirs=False)
    assert cfg.project.name == "LexiSense: Multi-Model Text Classification & Sentiment Pipeline"
    assert cfg.project.random_seed == 42
    assert cfg.dataset.source == "huggingface"
    assert cfg.dataset.name == "cardiffnlp/tweet_eval"
    assert cfg.dataset.subset == "sentiment"
    assert cfg.dataset.label_ids == [-1, 0, 1]
    assert cfg.dataset.labels == ["Negative", "Neutral", "Positive"]
    assert cfg.features.method == "tfidf"
    assert cfg.model.algorithm == "logistic_regression"


def test_missing_config_file_raises_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_config(tmp_path / "does_not_exist.toml", root_dir=tmp_path)


def test_missing_required_section_raises_error(tmp_path: Path) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text('[project]\nname = "Test"\nversion = "1.0"\n', encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Missing required configuration section"):
        load_config(bad_toml, root_dir=tmp_path)


def test_invalid_algorithm_raises_error(tmp_path: Path) -> None:
    original = Path("config.toml").read_text(encoding="utf-8")
    modified = original.replace(
        'algorithm = "logistic_regression"', 'algorithm = "random_forest_invalid"'
    )
    bad_toml = tmp_path / "invalid_algo.toml"
    bad_toml.write_text(modified, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_config(bad_toml, root_dir=tmp_path, create_dirs=False)


def test_invalid_ngram_range_raises_error(tmp_path: Path) -> None:
    original = Path("config.toml").read_text(encoding="utf-8")
    modified = original.replace("ngram_range = [1, 2]", "ngram_range = [3, 1]")
    bad_toml = tmp_path / "invalid_ngram.toml"
    bad_toml.write_text(modified, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_config(bad_toml, root_dir=tmp_path, create_dirs=False)


def test_directories_created_on_load(tmp_path: Path) -> None:
    original = Path("config.toml").read_text(encoding="utf-8")
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(original, encoding="utf-8")

    cfg = load_config(cfg_file, root_dir=tmp_path, create_dirs=True)
    assert cfg.plots_path.is_dir()
    assert cfg.reports_path.is_dir()
    assert cfg.model_path.is_dir()
    assert cfg.data_path.is_dir()
