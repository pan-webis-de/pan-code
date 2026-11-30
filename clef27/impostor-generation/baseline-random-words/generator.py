"""Random-words impostor baseline (lower bound) and minimal example of an impostor generator.

Impostors are English words sampled from an empirical unigram distribution (wordfreq), formatted as
pseudo-sentences of the same length as the text. They have plausible word frequencies but no syntax, topic
or style, so any useful impostor generator should do better.

To write your own generator, subclass ImpostorGenerator and implement ``generate`` (and optionally ``fit``).

Reference:
Gutekunst, K. M., et al. (2026). The Impostors Method as a Statistical Test for Authorship Verification With Large
Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
"""
import re
from typing import List, Optional

import numpy as np
from wordfreq import top_n_list, word_frequency

from pan27_impostors import ImpostorGenerator


class RandomWordsGenerator(ImpostorGenerator):
    def __init__(self, vocabulary_size: int = 50_000, mean_sentence_length: int = 22, seed: int = 42):
        super().__init__(seed=seed)
        words = [w for w in top_n_list("en", vocabulary_size) if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w)]
        frequencies = np.array([word_frequency(w, "en") for w in words], dtype=float)
        self.vocabulary = np.array(words, dtype=object)
        self.probabilities = frequencies / frequencies.sum()
        self.mean_sentence_length = mean_sentence_length

    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        n_words = max(1, len(text.split()))
        return [self._pseudo_document(n_words) for _ in range(n)]

    def _pseudo_document(self, n_words: int) -> str:
        words = list(self.rng.choice(self.vocabulary, size=n_words, p=self.probabilities))
        sentences, pos = [], 0
        while pos < len(words):
            length = max(1, int(self.rng.poisson(self.mean_sentence_length)))
            sentence = " ".join(words[pos : pos + length])
            sentences.append(sentence[:1].upper() + sentence[1:] + ".")
            pos += length
        return " ".join(sentences)
