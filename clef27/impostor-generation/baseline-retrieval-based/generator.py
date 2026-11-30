"""Retrieval-based impostor baseline following Koppel & Winter (2014): impostors retrieved "on the fly".

For every text:
1. Queries: ``n_queries`` queries of 3-5 random medium-frequency words of the text.
2. Universe: the top ``results_per_query`` documents of each query, retrieved from a local index (default:
   ~100,000 MS MARCO web documents with BM25; build it with build_index.py, see README.md).
3. Impostors: the ``ceil(n * n_potential_factor)`` documents most similar to the text (space-free character
   4-gram TF-IDF, min-max similarity) are the potential impostors, of which ``n`` are drawn at random.
Retrieved documents are truncated to the length of the text. The defaults follow Koppel & Winter (2014):
50 queries, 25 results per query, m = 250 potential and n = 25 impostors.

Koppel & Winter (2014) queried a web search engine; a fixed local index replaces it here because submissions run
without internet access. The corpus (``index``) and the retrieval model (``wmodel``) can be changed, e.g.
``--generator-args '{"index": "path/to/index", "wmodel": "DPH"}'``.

References:
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1),
178-187.
Gutekunst, K. M., et al. (2026). The Impostors Method as a Statistical Test for Authorship Verification With Large
Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
"""
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyterrier as pt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from pan27_impostors import ImpostorGenerationError, ImpostorGenerator
from pan27_impostors.features import make_vectorizer, normalize

_WORD_RE = re.compile(r"[a-z]+")


def medium_frequency_words(text: str, lower_pct: float = 30, upper_pct: float = 70) -> List[str]:
    """Non-stop words whose frequency in the text lies between the given percentiles (as in Gutekunst et al., 2026).

    Very frequent words say little about the topic, very rare ones retrieve too little; the middle band yields
    queries that find documents on similar topics.
    """
    counts = Counter(w for w in _WORD_RE.findall(text.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 1)
    if not counts:
        return []
    low, high = np.percentile(list(counts.values()), [lower_pct, upper_pct])
    return sorted(w for w, c in counts.items() if low <= c <= high)  # sorted: same queries for the same seed


def minmax_to_first(matrix) -> np.ndarray:
    """Min-max similarity sum(min(a, b)) / sum(max(a, b)) of row 0 (a) to every other row (b) of a sparse matrix.

    Uses sum(max(a, b)) = sum(a) + sum(b) - sum(min(a, b)) for non-negative vectors; min(a, b) is non-zero only
    on the features of a, so only those columns are touched.
    """
    a = matrix[0]  # a.indices: feature ids of the text, a.data: their weights
    sub = matrix[1:][:, a.indices].tocsr()  # other rows, restricted to the text's features (in a.indices order)
    rows = np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))  # row of each stored value of sub
    minimum = np.bincount(rows, weights=np.minimum(sub.data, a.data[sub.indices]), minlength=sub.shape[0])
    maximum = a.sum() + np.asarray(matrix[1:].sum(axis=1)).ravel() - minimum
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(maximum > 0, minimum / maximum, 0.0)


class RetrievalImpostorGenerator(ImpostorGenerator):
    def __init__(self, index: Optional[str] = None, wmodel: str = "BM25", n_queries: int = 50,
                 results_per_query: int = 25, n_potential_factor: float = 10.0, top_n: int = 100_000,
                 seed: int = 42):
        """
        :param index: PyTerrier index built with build_index.py; choose the corpus here (default: index/ next to
            this file, i.e. /index in the Docker image)
        :param wmodel: Terrier retrieval model, e.g. "BM25", "DPH", "PL2", "TF_IDF", "DirichletLM"
        :param n_queries: queries per text
        :param results_per_query: retrieved documents per query
        :param n_potential_factor: potential impostors m = ceil(n * factor); Koppel & Winter (2014): 250 / 25 = 10
        :param top_n: vocabulary size of the TF-IDF features (most frequent character 4-grams)
        """
        super().__init__(seed=seed)
        self.index = index or str(Path(__file__).resolve().parent / "index")
        if not Path(self.index, "data.properties").exists():
            raise ImpostorGenerationError(f"No PyTerrier index at {self.index}; build one with build_index.py.")
        # starts Java; returns docno and the stored text of the top results_per_query documents per query
        self.retriever = pt.terrier.Retriever(self.index, wmodel=wmodel, metadata=["docno", "text"],
                                              num_results=results_per_query)
        self.wmodel, self.n_queries, self.results_per_query = wmodel, n_queries, results_per_query
        self.n_potential_factor, self.top_n = n_potential_factor, top_n
        info = Path(self.index, "index_info.json")  # written by build_index.py: corpus, documents, ...
        self.index_info = json.loads(info.read_text()) if info.exists() else {}

    def describe(self) -> Dict:
        """Logged with the impostors in impostors.jsonl."""
        return {"index": self.index, **self.index_info, "wmodel": self.wmodel, "n_queries": self.n_queries,
                "results_per_query": self.results_per_query, "n_potential_factor": self.n_potential_factor}

    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        # 1. queries of 3-5 random medium-frequency words
        words = medium_frequency_words(text)
        if len(words) < 3:
            raise ImpostorGenerationError(f"Text {text_id} has too few medium-frequency words for queries.")
        queries = [" ".join(self.rng.choice(words, size=min(len(words), int(self.rng.integers(3, 6))), replace=False))
                   for _ in range(self.n_queries)]

        # 2. universe: union of the retrieved documents (docno -> text), cut to the length of the text
        results = self.retriever.transform(pt.new.queries(queries, [str(i) for i in range(len(queries))]))
        universe = dict(zip(results["docno"], results["text"]))
        if len(universe) < n:
            raise ImpostorGenerationError(f"Retrieved {len(universe)} documents for text {text_id}, fewer than {n}.")
        n_words = len(text.split())
        docs = [" ".join(doc.split()[:n_words]) for doc in universe.values()]

        # 3. the m documents most similar to the text are the potential impostors; draw n of them at random
        matrix = make_vectorizer(self.top_n).fit_transform([normalize(text)] + [normalize(d) for d in docs]).tocsr()
        similarity = minmax_to_first(matrix)  # row 0 is the text, rows 1.. are the documents
        n_potential = min(len(docs), max(n, int(np.ceil(n * self.n_potential_factor))))
        ranked = np.argsort(-similarity, kind="stable")[:n_potential]
        chosen = self.rng.choice(ranked, size=n, replace=False)
        return [docs[j] for j in chosen]
