"""Text preprocessing, features and similarity as in Koppel & Winter (2014)."""
import html
import re
import unicodedata
from functools import partial
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Remove markup, map to ASCII and collapse whitespace."""
    text = html.unescape(_TAG_RE.sub(" ", text))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _WS_RE.sub(" ", text).strip()


def upsample(text: str, min_tokens: int, rng: np.random.Generator) -> str:
    """Bootstrap whitespace tokens up to ``min_tokens`` (Bevendorff et al., 2019).

    Texts that already have ``min_tokens`` tokens are returned unchanged.
    """
    tokens = text.split()
    if not tokens or len(tokens) >= min_tokens:  # also covers min_tokens=0 (no upsampling)
        return text
    sampled = list(rng.permutation(tokens))
    sampled.extend(rng.choice(tokens, size=min_tokens - len(tokens), replace=True))
    return " ".join(sampled)


def space_free_char_ngrams(text: str, n: int = 4) -> List[str]:
    """Space-free character n-grams (Koppel & Winter, 2014).

    All character n-grams without whitespace, plus tokens of length n-2..n-1 padded with spaces.
    """
    text = _WS_RE.sub(" ", text.strip())
    grams = [text[i : i + n] for i in range(len(text) - n + 1) if " " not in text[i : i + n]]
    grams.extend(tok + " " * (n - len(tok)) for tok in text.split() if n - 2 <= len(tok) < n)
    return grams


def make_vectorizer(top_n: int, ngram_n: int = 4) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=partial(space_free_char_ngrams, n=ngram_n), max_features=top_n)


def minmax_similarity(reference: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Min-max similarity of one vector against each row of ``others``."""
    numerator = np.minimum(others, reference).sum(axis=1)
    denominator = np.maximum(others, reference).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, 0.0)
