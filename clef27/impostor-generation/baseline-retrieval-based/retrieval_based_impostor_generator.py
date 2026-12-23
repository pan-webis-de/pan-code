"""Retrieval-based impostor baseline following Koppel & Winter (2014): impostors retrieved "on the fly".

For every text:
1. Queries: ``n_queries`` queries of 3-5 random medium-frequency words of the text.
2. Universe: the top ``results_per_query`` documents of each query, retrieved with the search engine ChatNoir
   (https://www.chatnoir.eu; default: BM25 on the web documents of MS MARCO V1).
3. Impostors: the ``ceil(n * n_potential_factor)`` documents most similar to the text (space-free character
   4-gram TF-IDF, min-max similarity) are the potential impostors, of which ``n`` are drawn at random.
Retrieved documents are truncated to the length of the text. The defaults follow Koppel & Winter (2014):
50 queries, 25 results per query, m = 250 potential and n = 25 impostors.

The API key is read from the environment variable ``CHATNOIR_KEY``. The approach needs internet access, so it cannot run
on TIRA. The corpus (``index``) and the retrieval model (``search_method``) can be changed, e.g.,
``IMPOSTOR_INDEX=cw22 IMPOSTOR_SEARCH_METHOD=default``.

References:
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1),
178-187.
Gutekunst, K. M., et al. (2026). The Impostors Method as a Statistical Test for Authorship Verification With Large
Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
"""
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Literal, Optional

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from pan27_impostors import ImpostorGenerationError, ImpostorGenerator
from pan27_impostors.features import make_vectorizer, minmax_similarity, normalize, sample_most_similar

from chatnoir_client import ChatNoirClient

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


class RetrievalBasedImpostorGenerator(ImpostorGenerator):
    def __init__(self, index: str = "msmarco-document", search_method: Literal["default", "bm25"] = "bm25",
                 api_key: Optional[str] = None, n_queries: int = 50, results_per_query: int = 25,
                 n_potential_factor: float = 10.0, min_words: int = 300, top_n: int = 100_000,
                 cache_dir: str = "~/.cache/pan27-chatnoir", timeout: float = 60, max_attempts: int = 6,
                 concurrency: int = 4, seed: int = 42):
        """
        :param index: short name of the ChatNoir index, i.e., the corpus the impostors come from; several separated by
            commas (https://www.chatnoir.eu/docs/api-general)
        :param search_method: ChatNoir's retrieval model: "bm25" (plain BM25) or "default"
        :param api_key: default: the environment variable CHATNOIR_KEY
        :param n_queries: queries per text
        :param results_per_query: retrieved documents per query
        :param n_potential_factor: potential impostors m = ceil(n * factor); Koppel & Winter (2014): 250 / 25 = 10
        :param min_words: skip shorter documents
        :param top_n: vocabulary size of the TF-IDF features (most frequent character 4-grams)
        :param cache_dir: directory for ChatNoir's responses
        :param timeout: seconds per request
        :param max_attempts: attempts per request (rate limits, server errors and dropped connections are retried)
        :param concurrency: parallel requests
        """
        super().__init__(seed=seed)
        api_key = (api_key or os.environ.get("CHATNOIR_KEY", "")).strip()
        if not api_key:
            raise ImpostorGenerationError("Set CHATNOIR_KEY to your ChatNoir API key (https://www.chatnoir.eu/apikey/).")
        self.client = ChatNoirClient(api_key, cache_dir, timeout, max_attempts, concurrency)
        self.index, self.search_method = index, search_method
        self.n_queries, self.results_per_query, self.min_words = n_queries, results_per_query, min_words
        self.n_potential_factor, self.top_n, self.concurrency = n_potential_factor, top_n, concurrency

    def describe(self) -> Dict:
        """Logged with the impostors in impostors.jsonl."""
        return {"search_engine": "ChatNoir", "index": self.index, "search_method": self.search_method,
                "n_queries": self.n_queries, "results_per_query": self.results_per_query,
                "n_potential_factor": self.n_potential_factor, "min_words": self.min_words}

    def _parallel(self, function: Callable, items: List) -> List:
        """``function`` of every item, in the order of the items; the first error cancels the remaining requests."""
        with ThreadPoolExecutor(self.concurrency) as executor:
            futures = [executor.submit(function, item) for item in items]
            try:
                return [f.result() for f in futures]
            except BaseException:
                executor.shutdown(wait=False, cancel_futures=True)
                raise

    def _retrieve(self, queries: List[str]) -> List[str]:
        """Union of the documents retrieved for the queries, without markup and without documents that are too short."""
        indices = [i.strip() for i in self.index.split(",")]
        results = self._parallel(
            lambda query: self.client.search(query, indices, self.results_per_query, self.search_method), queries)
        hits = list(dict.fromkeys((hit["index"], hit["uuid"]) for result in results for hit in result))
        texts = self._parallel(lambda hit: self.client.full_text(*hit), hits)
        docs = dict.fromkeys(normalize(text) for text in texts if text)  # the same text may have several ids
        return [doc for doc in docs if len(doc.split()) >= self.min_words]

    def generate(self, text: str, n: int) -> List[str]:
        # 1. queries of 3-5 random medium-frequency words
        words = medium_frequency_words(text)
        if len(words) < 3:
            raise ImpostorGenerationError("The text has too few medium-frequency words for queries.")
        queries = [" ".join(self.rng.choice(words, size=min(len(words), int(self.rng.integers(3, 6))), replace=False))
                   for _ in range(self.n_queries)]

        # 2. universe: union of the retrieved documents, cut to the length of the text
        universe = self._retrieve(queries)
        if len(universe) < n:
            raise ImpostorGenerationError(f"Retrieved {len(universe)} documents with at least {self.min_words} words, "
                                          f"fewer than {n}.")
        n_words = len(text.split())
        docs = [" ".join(doc.split()[:n_words]) for doc in universe]

        # 3. the m documents most similar to the text are the potential impostors; draw n of them at random
        matrix = make_vectorizer(self.top_n).fit_transform([normalize(text)] + docs).tocsr()
        similarity = minmax_similarity(matrix[0], matrix[1:])  # row 0 is the text, rows 1.. are the documents
        return [docs[i] for i in sample_most_similar(similarity, n, self.n_potential_factor, self.rng)]
