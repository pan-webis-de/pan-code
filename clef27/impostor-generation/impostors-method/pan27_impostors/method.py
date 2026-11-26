"""The Impostors Method (Koppel & Winter, 2014) with a binomial test per direction.

For a pair (X, Y) the method runs two directions:

- ``xy``: X is the disputed text, Y the candidate. In each of ``rounds`` rounds, a random ``1 - portion_delete``
  share of the features is kept and X is compared to Y and to every impostor of Y (min-max similarity).
  Y "wins" the round if it is more similar to X than the most similar impostor.
- ``yx``: the same with roles swapped (impostors of X).

The impostors come from an ImpostorGenerator that is called on the spot for every text (see generator.py).

Two ways to turn the wins into a decision are reported:

- **Threshold** (traditional): ``score`` is the share of rounds won, averaged over both directions;
  same author if ``score > threshold``.
- **Hypothesis test**: under H0 ("Y is just another impostor"), the candidate wins a round with probability
  ``1 / (1 + n_impostors)``. A right-tailed binomial test per direction gives a p-value; both p-values are
  Bonferroni-corrected. Same author if both directions reject H0 at ``alpha``, different author if neither
  does. If the directions disagree, the pair is left unanswered (0.5) or counted as different author,
  depending on ``disagreement``.

References
----------
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1).
Bevendorff, J., Stein, B., Hagen, M., & Potthast, M. (2019). Generalizing Unmasking for Short Texts. NAACL.
"""
import logging
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from pan27_impostors.features import make_vectorizer, minmax_similarity, normalize, upsample
from pan27_impostors.generator import ImpostorGenerator
from pan27_impostors.validity import filter_impostors

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImpostorsMethodConfig:
    n_impostors: int = 25  # impostors per text that are used (Koppel & Winter, 2014: 25)
    rounds: int = 100  # random feature-subset rounds (Koppel & Winter, 2014: 100)
    portion_delete: float = 0.5  # share of features removed per round (Koppel & Winter, 2014: 50%)
    top_n: int = 100_000  # most frequent space-free char n-grams (Koppel & Winter, 2014: 100,000)
    ngram_n: int = 4  # character n-gram length (Koppel & Winter, 2014: 4)
    min_tokens: int = 500  # upsample shorter texts and impostors to this many tokens (0: no upsampling)
    alpha: float = 0.05  # significance level (family-wise, Bonferroni over both directions)
    threshold: float = 0.1  # decision threshold on the score for the traditional variant
    disagreement: Literal["unanswered", "different"] = "unanswered"
    min_valid_impostors: int = 2  # fewer valid impostors -> direction cannot be tested; TODO: raise for more conservative evaluation
    max_containment: float = 0.5  # validity rule, see validity.py
    seed: int = 42


@dataclass
class PairResult:
    id: str
    score: float  # share of rounds won, mean over both directions; 0.5 if the pair is not valid
    value_test: float  # pair's verdict from the hypothesis test: 1 same author, 0 different author, 0.5 unanswered
    value_threshold: float  # pair's verdict from the threshold
    valid: bool  # True only if both directions had enough valid impostors; otherwise the pair is unanswered
    wins: Dict[str, Optional[int]] = field(default_factory=dict)
    p_values: Dict[str, Optional[float]] = field(default_factory=dict)  # Bonferroni-corrected
    impostors_used: Dict[str, int] = field(default_factory=dict)  # kept per text id, e.g. {"x": 8, "y": 6}
    # dropped per text id and reason (see validity.py), e.g. {"x": {"duplicate": 1}, "y": {}}
    impostors_dropped: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


class ImpostorsMethod:
    def __init__(self, config: Optional[ImpostorsMethodConfig] = None):
        self.config = config or ImpostorsMethodConfig()

    # ------------------------------------------------------------------ single pair
    def verify_pair(
        self,
        pair_id: str,
        text_ids: Sequence[str],
        text_x: str,
        text_y: str,
        impostors_x: Sequence[str],
        impostors_y: Sequence[str],
    ) -> PairResult:
        cfg = self.config
        rng = np.random.default_rng([cfg.seed, zlib.crc32(str(pair_id).encode("utf-8"))])
        id_x, id_y = text_ids
        kept_x, dropped_x = filter_impostors(impostors_x, [text_x, text_y], cfg.max_containment)
        kept_y, dropped_y = filter_impostors(impostors_y, [text_x, text_y], cfg.max_containment)

        # TF-IDF over [X, Y, impostors of X..., impostors of Y...]
        corpus = [upsample(normalize(t), cfg.min_tokens, rng) for t in [text_x, text_y, *kept_x, *kept_y]]
        matrix = make_vectorizer(cfg.top_n, cfg.ngram_n).fit_transform(corpus).toarray().astype(np.float32)
        imps_x = list(range(2, 2 + len(kept_x)))
        imps_y = list(range(2 + len(kept_x), len(corpus)))

        # "xy": X disputed, Y candidate against the impostors of Y; "yx": the other way round
        wins, p_values = {}, {}
        for name, disputed, candidate, imps in (("xy", 0, 1, imps_y), ("yx", 1, 0, imps_x)):
            if len(imps) < cfg.min_valid_impostors:
                wins[name] = p_values[name] = None
                continue
            wins[name] = self._count_wins(matrix, disputed, [candidate, *imps], rng)
            p = binomtest(wins[name], cfg.rounds, 1 / (1 + len(imps)), alternative="greater").pvalue
            p_values[name] = min(1.0, 2 * p)  # Bonferroni over the two directions

        # strict: the pair is only answered if both directions could be tested
        valid = all(w is not None for w in wins.values())
        if not valid:
            score, value_test, value_threshold = 0.5, 0.5, 0.5
        else:
            score = float(np.mean([w / cfg.rounds for w in wins.values()]))
            value_threshold = 1.0 if score > cfg.threshold else 0.0
            value_test = self._test_decision(list(p_values.values()))

        return PairResult(
            id=pair_id, score=score, value_test=value_test, value_threshold=value_threshold, valid=valid,
            wins=wins, p_values=p_values,
            impostors_used={id_x: len(kept_x), id_y: len(kept_y)},
            impostors_dropped={id_x: dropped_x, id_y: dropped_y},
        )

    def _count_wins(self, matrix: np.ndarray, disputed: int, rows: List[int], rng: np.random.Generator) -> int:
        """Rounds in which ``rows[0]`` (the candidate) is more similar to ``disputed`` than all other rows."""
        n_features = matrix.shape[1]
        n_keep = max(1, round(n_features * (1 - self.config.portion_delete)))
        won = 0
        for _ in range(self.config.rounds):
            keep = rng.choice(n_features, size=n_keep, replace=False)
            sims = minmax_similarity(matrix[disputed, keep], matrix[np.ix_(rows, keep)])
            won += int(sims[0] > sims[1:].max())
        return won

    def _test_decision(self, p_values: List[float]) -> float:
        """1 if both directions reject H0, 0 if neither does, 0.5 (or 0, see ``disagreement``) otherwise."""
        rejects = [p < self.config.alpha for p in p_values]
        if all(rejects):
            return 1.0
        if not any(rejects):
            return 0.0
        return 0.5 if self.config.disagreement == "unanswered" else 0.0

    # ------------------------------------------------------------------ many pairs
    def verify(
        self,
        pairs: List[Dict],
        texts: Dict[str, str],
        generator: ImpostorGenerator,
        jobs: int = 1,
        fit: bool = True,
    ) -> Tuple[List[PairResult], Dict[str, List[str]]]:
        """Verify all pairs, generating impostors on the spot.

        ``generator.fit`` is called once with all texts (unless ``fit`` is False), then ``generator.generate`` is
        called (via ``generator(...)``, which checks the output) for each text the first time a pair needs it. Generation runs in this process; scoring runs in
        ``jobs`` worker processes while the generator continues with the next texts.

        :return: the results (in the order of ``pairs``) and the impostors generated per text id
        """
        for p in pairs:
            for tid in p["text_ids"]:
                if tid not in texts:
                    raise KeyError(f"Text {tid} of pair {p['id']} not found.")
        if fit:
            start = time.perf_counter()
            generator.fit(dict(texts))
            generator.fit_seconds = time.perf_counter() - start

        cache: Dict[str, List[str]] = {}  # text id -> impostors; one set per text and run

        def impostors_for(tid: str) -> List[str]:
            if tid not in cache:
                cache[tid] = generator(texts[tid], self.config.n_impostors, text_id=tid)  # checks the output
            return cache[tid]

        def tasks():
            for p in pairs:
                id_x, id_y = p["text_ids"]
                yield (p["id"], (id_x, id_y), texts[id_x], texts[id_y], impostors_for(id_x), impostors_for(id_y))

        if jobs == 1:
            results = [self.verify_pair(*t) for t in tasks()]
        else:
            with ProcessPoolExecutor(max_workers=jobs if jobs > 0 else None) as pool:
                futures = [pool.submit(_verify_task, self.config, t) for t in tasks()]
                results = [f.result() for f in futures]
        return results, cache


def _verify_task(config: ImpostorsMethodConfig, task) -> PairResult:
    return ImpostorsMethod(config).verify_pair(*task)
