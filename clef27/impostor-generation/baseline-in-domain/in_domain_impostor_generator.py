""""In-Domain" impostors as in Koppel & Winter (2014) and Gutekunst et al. (2026).

Impostors are other texts of an in-domain collection (``IMPOSTOR_COLLECTION``, e.g., the dataset itself). For every
text, the ``n * n_potential_factor`` most similar other texts (space-free character 4-gram TF-IDF, min-max similarity)
are the potential impostors, of which ``n`` are drawn at random (Gutekunst et al., 2026: 50 of 75, i.e., factor 1.5).

Difference to Gutekunst et al. (2026), who sample from texts on the same topic or task and by other authors: approaches
get neither topics nor authors, so the whole collection is the pool, and texts by the same author can become impostors.

References:
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1),
178-187.
Gutekunst, K. M., et al. (2026). The Impostors Method as a Statistical Test for Authorship Verification With Large
Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
"""
from typing import List, Tuple

import numpy as np

from pan27_impostors import CollectionImpostorGenerator, ImpostorGenerationError
from pan27_impostors.features import make_vectorizer, minmax_similarity, sample_most_similar


class InDomainImpostorGenerator(CollectionImpostorGenerator):
    def __init__(self, n_potential_factor: float = 1.5, top_n: int = 100_000, seed: int = 42):
        super().__init__(seed=seed)
        self.n_potential_factor = n_potential_factor  # candidate pool size (later: draw n among them): ceil(n * factor)
        self.top_n = top_n  # vocabulary size: keep the top_n most frequent character 4-grams of the collection

    def fit(self, collection: Tuple[str, ...]) -> None:
        """Index the texts the impostors are drawn from.

        :param collection: distinct in-domain texts; may include those later passed to ``generate``
        """
        self.texts = list(collection)
        self.index = {text: k for k, text in enumerate(self.texts)}
        self.vectorizer = make_vectorizer(self.top_n)
        self.matrix = self.vectorizer.fit_transform(self.texts).tocsc()  # rows: texts; CSC for fast column access

    def generate(self, text: str, n: int) -> List[str]:
        if not hasattr(self, "index"):
            raise ImpostorGenerationError("Call fit() with the collection before generate().")
        similarity = minmax_similarity(self.vectorizer.transform([text]), self.matrix)
        if text in self.index:
            similarity[self.index[text]] = -np.inf  # the text itself is not a candidate
        return [self.texts[i] for i in sample_most_similar(similarity, n, self.n_potential_factor, self.rng)]
