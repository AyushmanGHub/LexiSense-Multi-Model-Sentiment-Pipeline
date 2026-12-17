"""Feature extraction builders (TF-IDF and Bag-of-Words)."""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from core.config import FeaturesConfig


def build_vectorizer(config: FeaturesConfig) -> TfidfVectorizer | CountVectorizer:
    """Instantiate a text vectorizer from FeaturesConfig."""
    if config.method == "tfidf":
        tfidf_cfg = config.tfidf
        return TfidfVectorizer(
            max_features=tfidf_cfg.max_features,
            ngram_range=(tfidf_cfg.ngram_range[0], tfidf_cfg.ngram_range[1]),
            min_df=tfidf_cfg.min_df,
            max_df=tfidf_cfg.max_df,
            sublinear_tf=tfidf_cfg.sublinear_tf,
            use_idf=tfidf_cfg.use_idf,
        )

    if config.method == "bow":
        bow_cfg = config.bow
        return CountVectorizer(
            max_features=bow_cfg.max_features,
            ngram_range=(bow_cfg.ngram_range[0], bow_cfg.ngram_range[1]),
            min_df=bow_cfg.min_df,
            max_df=bow_cfg.max_df,
        )

    raise ValueError(f"Unsupported feature extraction method: '{config.method}'")
