"""Text preprocessing, features, similarity and selection as in Koppel & Winter (2014).
"""
import html
import re
import unicodedata
from functools import partial
from typing import List

import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer

from pan27_impostors.generator import ImpostorGenerationError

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


def minmax_similarity(reference, others) -> np.ndarray:
    """Min-max similarity sum(min(a, b)) / sum(max(a, b)) of one vector (a) to each row (b) of ``others``.

    Both are dense arrays or both are sparse matrices (``reference`` with one row) with non-negative values. For
    repeated calls with the same sparse ``others``, the CSC format is fastest.
    """
    if issparse(others):
        # min(a, b) is non-zero only on the features of a, so only those columns are needed;
        # sum(max(a, b)) = sum(a) + sum(b) - sum(min(a, b)) for non-negative vectors
        a = reference.tocsr()  # a.indices: the features of a, a.data: their weights
        shared = others[:, a.indices].tocoo()
        numerator = np.bincount(shared.row, weights=np.minimum(shared.data, a.data[shared.col]),
                                minlength=others.shape[0])
        denominator = a.sum() + np.asarray(others.sum(axis=1)).ravel() - numerator
    else:
        numerator = np.minimum(others, reference).sum(axis=1)
        denominator = np.maximum(others, reference).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, 0.0)


def sample_most_similar(similarity: np.ndarray, n: int, n_potential_factor: float, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` of the ``ceil(n * n_potential_factor)`` most similar candidates ("potential impostors") at random.

    :param similarity: similarity of the text to every candidate; -inf excludes a candidate
    :return: the indices of the drawn candidates
    """
    n_candidates = int(np.sum(similarity > -np.inf))
    if n_candidates < n:
        raise ImpostorGenerationError(f"Only {n_candidates} candidates for {n} impostors.")
    n_potential = min(n_candidates, max(n, int(np.ceil(n * n_potential_factor))))
    ranked = np.argsort(-similarity, kind="stable")[:n_potential]
    return rng.choice(ranked, size=n, replace=False)
