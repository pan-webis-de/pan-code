"""In-data impostor baseline following Koppel & Winter (2014).

Impostors are other texts of the same dataset. For every text, the ``n * n_potential_factor`` most similar
other texts (space-free character 4-gram TF-IDF, min-max similarity) are the potential impostors, of which
``n`` are drawn at random.

Koppel & Winter (2014) also retrieved impostors on the fly via web search; that is not possible here because
submissions run without internet access.

Reference: Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author.
JASIST 65(1), 178-187.
"""
from typing import Dict, List, Optional

import numpy as np

from pan27_impostors import ImpostorGenerationError, ImpostorGenerator
from pan27_impostors.features import make_vectorizer


class InDataImpostorGenerator(ImpostorGenerator):
    def __init__(self, n_potential_factor: float = 1.5, top_n: int = 100_000, seed: int = 42):
        super().__init__(seed=seed)
        self.n_potential_factor = n_potential_factor  # candidate pool size (later: draw n among them): ceil(n * factor)
        self.top_n = top_n  # vocabulary size: keep the top_n most frequent character 4-grams of the collection

    def fit(self, collection: Dict[str, str]) -> None:
        self.ids = list(collection)
        self.texts = [collection[i] for i in self.ids]
        self.index = {tid: k for k, tid in enumerate(self.ids)}
        self.matrix = make_vectorizer(self.top_n).fit_transform(self.texts).tocsr()  # rows: texts; CSR (Compressed Sparse Row) format for speed
        self.columns = self.matrix.tocsc()  # same matrix, fast column access for _minmax
        self.row_sums = np.asarray(self.matrix.sum(axis=1)).ravel()

    def _minmax(self, k: int) -> np.ndarray:
        """Min-max similarity of text ``k`` to every text, vectorized over the sparse TF-IDF matrix.

        Uses sum(max(a, b)) = sum(a) + sum(b) - sum(min(a, b)) for non-negative vectors; min(a, b) is non-zero
        only on the features of ``a``, so only those columns are touched.
        """
        a = self.matrix[k]  # tfidf vector of text k, format: a.indices holds the feature ids and a.data holds the matching weights.
        sub = self.columns[:, a.indices]  # keep only features of text k for all texts; flat array of all stored values
        # reformat sub: a.data[feature] stores a's and other texts' (i.e., sub's) values for the same feature -> speed up computation
        feature = np.repeat(np.arange(len(a.indices)), np.diff(sub.indptr))  # sub.indptr = column-pointer array of a sparse matrix in CSC format
        minimum = np.bincount(sub.indices, weights=np.minimum(sub.data, a.data[feature]), minlength=len(self.ids))  # bincount: sums up min values for each text (=by row); minlength: 0 if they have no features in common with text k
        maximum = self.row_sums[k] + self.row_sums - minimum    # uses precomputed text sums
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(maximum > 0, minimum / maximum, 0.0)

    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        if text_id not in self.index:
            raise ImpostorGenerationError(f"Text {text_id} was not part of the collection passed to fit().")
        if len(self.ids) <= n:
            raise ImpostorGenerationError(f"The collection has {len(self.ids)} texts, too few for {n} in-data impostors.")
        k = self.index[text_id]
        similarity = self._minmax(k)
        similarity[k] = -np.inf  # never the text itself
        n_potential = min(len(self.ids) - 1, max(n, int(np.ceil(n * self.n_potential_factor))))
        ranked = np.argsort(-similarity, kind="stable")[:n_potential]
        chosen = self.rng.choice(ranked, size=min(n, len(ranked)), replace=False)
        return [self.texts[j] for j in chosen]
