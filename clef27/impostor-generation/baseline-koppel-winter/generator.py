"""In-domain impostor baseline following Koppel & Winter (2014).

Impostors are other texts of the same dataset. For every text, the ``n * n_potential_factor`` most similar
other texts (space-free character 4-gram TF-IDF, min-max similarity) are the potential impostors, of which
``n`` are drawn at random.

Impostors are thus only matched on genre (same dataset), not on author attributes such as age or sex (unlike
Gutekunst et al., 2026). If the dataset contains several texts by the same author, these can become impostors.

Koppel & Winter (2014) also retrieved impostors on the fly via web search; that is not possible here because
submissions run without internet access.

References:
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1),
178-187.
Gutekunst, K. M., et al. (2026). The Impostors Method as a Statistical Test for Authorship Verification With Large
Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
"""
from typing import Dict, List, Optional

import numpy as np

from pan27_impostors import ImpostorGenerationError, ImpostorGenerator
from pan27_impostors.features import make_vectorizer


class InDomainImpostorGenerator(ImpostorGenerator):
    def __init__(self, n_potential_factor: float = 1.5, top_n: int = 100_000, seed: int = 42):
        super().__init__(seed=seed)
        self.n_potential_factor = n_potential_factor  # candidate pool size (later: draw n among them): ceil(n * factor)
        self.top_n = top_n  # vocabulary size: keep the top_n most frequent character 4-grams of the collection

    def fit(self, collection: Dict[str, str]) -> None:
        """Index the texts the impostors are drawn from.

        :param collection: text id -> text, e.g. ``{"eb6e5842-...": "You miserable little wretches ...", ...}``. The
            ids are the ones later passed to ``generate`` as ``text_id``. The Impostors Method passes all texts of
            the dataset.
        """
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
        if not hasattr(self, "index"):
            raise ImpostorGenerationError("Call fit() with the collection (dict text id -> text) before generate().")
        if text_id not in self.index:
            raise ImpostorGenerationError(
                f"text_id {text_id!r} is not in the collection passed to fit() (dict text id -> text with "
                f"{len(self.ids)} texts); this generator needs the id of the text to find it in that collection."
            )
        if len(self.ids) <= n:
            raise ImpostorGenerationError(f"The collection has {len(self.ids)} texts, too few for {n} in-domain impostors.")
        k = self.index[text_id]                    # row of the text in the TF-IDF matrix
        similarity = self._minmax(k)               # min-max similarity of text k to every text
        similarity[k] = -np.inf                    # the text itself is never ranked as a candidate
        n_potential = min(len(self.ids) - 1, max(n, int(np.ceil(n * self.n_potential_factor)))) # pool size m = ceil(n·factor), at least n, at most "all other texts"
        ranked = np.argsort(-similarity, kind="stable")[:n_potential]   # ids of the m most similar texts
        chosen = self.rng.choice(ranked, size=min(n, len(ranked)), replace=False)  # n of them at random (seeded)
        return [self.texts[j] for j in chosen]
