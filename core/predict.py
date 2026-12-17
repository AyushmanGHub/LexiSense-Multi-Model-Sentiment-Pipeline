"""Reusable inference helpers for LexiSense."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from core.config import REPO_ROOT, load_config

DEFAULT_LABEL_IDS = [-1, 0, 1]
DEFAULT_LABELS = ["Negative", "Neutral", "Positive"]


def _resolve_default_paths(
    config_path: str | Path = "config.toml",
) -> tuple[Path, Path, list[int], list[str]]:
    try:
        cfg = load_config(config_path, create_dirs=False, apply_seed=False)
        return (
            cfg.model_path / "sentiment_pipeline.pkl",
            cfg.model_path / "model_metadata.json",
            cfg.dataset.label_ids,
            cfg.dataset.labels,
        )
    except Exception:
        return (
            REPO_ROOT / "models" / "sentiment_pipeline.pkl",
            REPO_ROOT / "models" / "model_metadata.json",
            DEFAULT_LABEL_IDS,
            DEFAULT_LABELS,
        )


def load_metadata(
    metadata_path: str | Path | None = None,
    config_path: str | Path = "config.toml",
) -> dict[str, Any]:
    """Load model metadata JSON if available."""
    _, default_meta_path, default_ids, default_labels = _resolve_default_paths(config_path)
    target = Path(metadata_path) if metadata_path else default_meta_path
    if not target.exists():
        return {"label_ids": default_ids, "labels": default_labels}
    return json.loads(target.read_text(encoding="utf-8"))


def load_model(
    model_path: str | Path | None = None,
    config_path: str | Path = "config.toml",
) -> Any:
    """Load the persisted sklearn sentiment pipeline from disk."""
    default_model_path, _, _, _ = _resolve_default_paths(config_path)
    target = Path(model_path) if model_path else default_model_path
    if not target.exists():
        raise FileNotFoundError(
            f"Trained model not found at {target}. Run 'python -m core.pipeline --config config.toml' first."
        )
    return joblib.load(target)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def _resolve_label_mapping(
    labels: list[str] | None,
    label_ids: list[int] | None,
) -> tuple[list[int], list[str], dict[int, str]]:
    meta = load_metadata() if (labels is None or label_ids is None) else {}
    resolved_ids = label_ids or meta.get("label_ids", DEFAULT_LABEL_IDS)
    resolved_labels = labels or meta.get("labels", DEFAULT_LABELS)
    return resolved_ids, resolved_labels, dict(zip(resolved_ids, resolved_labels))


def _extract_probs_for_batch(
    model: Any,
    texts: list[str],
    label_ids: list[int],
    label_map: dict[int, str],
) -> list[dict[str, float]]:
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(texts)
    elif hasattr(model, "decision_function"):
        decisions = np.atleast_2d(model.decision_function(texts))
        raw_probs = np.array([_softmax(row) for row in decisions])
    else:
        preds = model.predict(texts)
        raw_probs = np.zeros((len(texts), len(label_ids)), dtype=float)
        id_to_col = {cid: idx for idx, cid in enumerate(label_ids)}
        for i, p in enumerate(preds):
            raw_probs[i, id_to_col.get(int(p), 0)] = 1.0

    model_classes = getattr(model, "classes_", None)
    results: list[dict[str, float]] = []
    for row in raw_probs:
        if model_classes is not None and len(model_classes) == len(row):
            prob_by_id = {int(c): float(p) for c, p in zip(model_classes, row)}
            results.append(
                {label_map[cid]: round(prob_by_id.get(cid, 0.0), 4) for cid in label_ids}
            )
        else:
            results.append(
                {
                    label_map[cid]: round(float(prob), 4)
                    for cid, prob in zip(label_ids, row[: len(label_ids)])
                }
            )
    return results


def get_probabilities(
    text: str,
    model: Any | None = None,
    labels: list[str] | None = None,
    label_ids: list[int] | None = None,
) -> dict[str, float]:
    """Return model-estimated class probabilities for a single text."""
    loaded_model = model or load_model()
    resolved_ids, _, label_map = _resolve_label_mapping(labels, label_ids)
    return _extract_probs_for_batch(loaded_model, [text], resolved_ids, label_map)[0]


def predict_sentiment(
    text: str,
    model: Any | None = None,
    labels: list[str] | None = None,
    label_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Predict sentiment label and class probabilities for a single text."""
    loaded_model = model or load_model()
    resolved_ids, _, label_map = _resolve_label_mapping(labels, label_ids)
    pred_id = int(loaded_model.predict([text])[0])
    probs = _extract_probs_for_batch(loaded_model, [text], resolved_ids, label_map)[0]
    sentiment = label_map.get(pred_id, str(pred_id))
    return {
        "text": text,
        "sentiment": sentiment,
        "probabilities": probs,
    }


def predict_batch(
    texts: list[str],
    model: Any | None = None,
    labels: list[str] | None = None,
    label_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Predict sentiment labels and class probabilities for a list of texts."""
    if not texts:
        return []
    loaded_model = model or load_model()
    resolved_ids, _, label_map = _resolve_label_mapping(labels, label_ids)
    preds = loaded_model.predict(texts)
    probs_list = _extract_probs_for_batch(loaded_model, texts, resolved_ids, label_map)

    results: list[dict[str, Any]] = []
    for text, pred_val, probs in zip(texts, preds, probs_list):
        pred_id = int(pred_val)
        sentiment = label_map.get(pred_id, str(pred_id))
        results.append(
            {
                "text": text,
                "sentiment": sentiment,
                "probabilities": probs,
            }
        )
    return results
