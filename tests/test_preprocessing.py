"""Tests for text preprocessing and feature extraction."""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from core.config import BowConfig, FeaturesConfig, PreprocessingConfig, TfidfConfig
from core.features import build_vectorizer
from core.preprocessing import TextPreprocessor, clean_text


def test_clean_text_urls_html_and_lowercase() -> None:
    cfg = PreprocessingConfig(
        lowercase=True,
        remove_urls=True,
        remove_html=True,
        handle_emojis=False,
    )
    raw = "<b>Great</b> product! Check https://example.com/item"
    cleaned = clean_text(raw, cfg)
    assert "https://example.com" not in cleaned
    assert "<b>" not in cleaned
    assert "great" in cleaned


def test_clean_text_preserves_negation_when_stopwords_removed() -> None:
    cfg = PreprocessingConfig(
        lowercase=True,
        remove_stopwords=True,
        preserve_negation=True,
        remove_punctuation=True,
    )
    cleaned = clean_text("This is NOT good at all", cfg)
    assert "not" in cleaned.split()
    assert "good" in cleaned.split()
    assert "this" not in cleaned.split()


def test_clean_text_handles_empty_and_none() -> None:
    cfg = PreprocessingConfig()
    assert clean_text("", cfg) == ""
    assert clean_text("   ", cfg) == ""
    assert clean_text(None, cfg) == ""


def test_text_preprocessor_transformer() -> None:
    transformer = TextPreprocessor(PreprocessingConfig(lowercase=True, remove_urls=True))
    out = transformer.fit_transform(["Hello https://t.co/abc", "WORST DAY"])
    assert out == ["hello", "worst day"]


def test_build_vectorizer_tfidf_and_bow() -> None:
    tfidf_vec = build_vectorizer(
        FeaturesConfig(method="tfidf", tfidf=TfidfConfig(max_features=500, ngram_range=[1, 2]))
    )
    assert isinstance(tfidf_vec, TfidfVectorizer)
    assert tfidf_vec.max_features == 500
    assert tfidf_vec.ngram_range == (1, 2)

    bow_vec = build_vectorizer(
        FeaturesConfig(method="bow", bow=BowConfig(max_features=200, ngram_range=[1, 1]))
    )
    assert isinstance(bow_vec, CountVectorizer)
    assert bow_vec.max_features == 200
    assert bow_vec.ngram_range == (1, 1)
