"""Configuration-driven text preprocessing and sklearn transformer."""

from __future__ import annotations

import html
import re
from typing import Any, Iterable

from sklearn.base import BaseEstimator, TransformerMixin

from core.config import PreprocessingConfig

try:
    import emoji as _emoji_lib
except ImportError:  # pragma: no cover
    _emoji_lib = None

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_PUNCT_RE = re.compile(r"[^\w\s']")
_MULTISPACE_RE = re.compile(r"\s+")

NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "nor",
        "neither",
        "never",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "barely",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "wouldn't",
        "wouldnt",
        "can't",
        "cant",
        "cannot",
        "couldn't",
        "couldnt",
        "shouldn't",
        "shouldnt",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
        "haven't",
        "havent",
        "hasn't",
        "hasnt",
        "hadn't",
        "hadnt",
        "ain't",
        "aint",
    }
)

DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "should",
        "now",
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
    }
)


def _demojize_text(text: str) -> str:
    if _emoji_lib is None:
        return text
    return _emoji_lib.demojize(text, delimiters=(" emoji_", " "))


def clean_text(text: Any, config: PreprocessingConfig | None = None) -> str:
    """Clean a single text string according to PreprocessingConfig."""
    if text is None:
        return ""
    value = str(text)
    if not value.strip():
        return ""

    cfg = config or PreprocessingConfig()

    if cfg.remove_html:
        value = html.unescape(value)
        value = _HTML_TAG_RE.sub(" ", value)

    if cfg.remove_urls:
        value = _URL_RE.sub(" ", value)

    if cfg.remove_mentions:
        value = _MENTION_RE.sub(" ", value)

    if cfg.remove_hashtags:
        value = _HASHTAG_RE.sub(" ", value)

    if cfg.handle_emojis:
        value = _demojize_text(value)

    if cfg.lowercase:
        value = value.lower()

    if cfg.remove_punctuation:
        value = _PUNCT_RE.sub(" ", value)

    tokens = _MULTISPACE_RE.sub(" ", value).strip().split()

    if cfg.remove_stopwords:
        stop_set = DEFAULT_STOPWORDS - NEGATION_WORDS if cfg.preserve_negation else DEFAULT_STOPWORDS
        tokens = [tok for tok in tokens if tok.lower() not in stop_set]

    if cfg.min_token_length > 1:
        tokens = [tok for tok in tokens if len(tok) >= cfg.min_token_length]

    return " ".join(tokens)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer wrapping clean_text."""

    def __init__(self, config: PreprocessingConfig | dict[str, Any] | None = None) -> None:
        self.config = config

    def _resolve_config(self) -> PreprocessingConfig:
        if self.config is None:
            return PreprocessingConfig()
        if isinstance(self.config, PreprocessingConfig):
            return self.config
        return PreprocessingConfig(**self.config)

    def fit(self, X: Iterable[Any], y: Any = None) -> "TextPreprocessor":
        return self

    def transform(self, X: Iterable[Any]) -> list[str]:
        cfg = self._resolve_config()
        return [clean_text(item, cfg) for item in X]
