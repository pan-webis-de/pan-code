"""Step 1 of the evaluation: predictions for the pairs, given the impostors.

``VerificationMethod`` is the interface, ``ImpostorsMethod`` the official method of the task. To change the method, set
other hyperparameters (``ImpostorsMethod(rounds=50)``) or write another subclass of ``VerificationMethod``. Methods
see the pairs and the impostors, but no labels (``TextPair`` has none).

The Impostors Method
-------------------------------------------------------------------------------

For a pair (X, Y) the method runs two directions:

- ``xy``: X is the disputed text, Y the candidate. In each of ``rounds`` rounds, a random ``1 - portion_delete``
  share of the features is kept and X is compared to Y and to every impostor of Y (min-max similarity).
  Y "wins" the round if it is more similar to X than the most similar impostor.
- ``yx``: the same with roles swapped (impostors of X).

Two ways to turn the wins into a decision are reported:

- Threshold (traditional): ``score`` is the share of rounds won, averaged over both directions;
  same author if ``score > threshold``.
- Hypothesis test: under H0 ("Y is just another impostor"), the candidate wins a round with probability
  ``1 / (1 + n_impostors)``. A right-tailed binomial test per direction gives a p-value; both p-values are
  Bonferroni-corrected. Same author if both directions reject H0 at ``alpha``, different author if neither
  does. If the directions disagree, the pair is left unanswered (0.5) or counted as different author,
  depending on ``disagreement``.

References
----------
Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. JASIST 65(1).
Bevendorff, J., Stein, B., Hagen, M., & Potthast, M. (2019). Generalizing Unmasking for Short Texts. NAACL.
Gutekunst, K. M., Winter, Y., & Potthast, M. (2026). The Impostors Method as a Statistical Test for Authorship
Verification With Large Language Models as Sampling Source for Hard Negatives. Findings of EMNLP.
"""
import zlib
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
from itertools import repeat
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from pan27_impostors.features import make_vectorizer, minmax_similarity, normalize, upsample
from pan27_impostors.validity import filter_impostors


@dataclass(frozen=True)
class TextPair:
    """A pair to verify. It deliberately has no label."""

    id: str
    text_ids: Tuple[str, str]
    texts: Tuple[str, str]


@dataclass(frozen=True)
class Prediction:
    """What a verification method says about one pair; one line of predictions.jsonl."""

    id: str
    score: float  # in [0, 1], higher: more likely the same author; 0.5 if the pair is not valid
    # decision rule -> 1 same author, 0 different author, 0.5 unanswered; "value_<rule>" in predictions.jsonl
    decisions: Dict[str, float]
    valid: bool = True  # False: the pair could not be tested (e.g., too few valid impostors) and is unanswered
    # positions in the list of impostors; predictions.jsonl has the impostor ids instead (see to_dict)
    impostors_used: Dict[str, List[int]] = field(default_factory=dict)  # kept per text id, e.g., {"x": [0, 2], "y": [1]}
    # dropped per text id and reason (see validity.py), e.g., {"x": {"duplicate": [1]}, "y": {}}
    impostors_dropped: Dict[str, Dict[str, List[int]]] = field(default_factory=dict)
    details: Dict = field(default_factory=dict)  # anything else worth logging, e.g., wins and p-values

    def to_dict(self, impostor_ids: Dict[str, List[str]]) -> Dict:
        """The line of predictions.jsonl. Positions are replaced by ``impostor_ids`` (text id -> ids)."""
        def ids(text_id: str, positions: List[int]) -> List[str]:
            return [impostor_ids[text_id][i] for i in positions]

        return {"id": self.id, "score": self.score, **{f"value_{rule}": v for rule, v in self.decisions.items()},
                "valid": self.valid, **self.details,
                "impostors_used": {tid: ids(tid, positions) for tid, positions in self.impostors_used.items()},
                "impostors_dropped": {tid: {reason: ids(tid, positions) for reason, positions in reasons.items()}
                                      for tid, reasons in self.impostors_dropped.items()}}


class VerificationMethod(ABC):
    """Decides for pairs of texts whether they have the same author, given impostors for each text.

    Implement ``verify_pair``. Hyperparameters are constructor arguments (on the command line:
    environment variables with the prefix ``IMPOSTOR_METHOD_``, e.g., ``IMPOSTOR_METHOD_ROUNDS=50``); make the subclass a frozen dataclass to have
    them logged automatically. Pairs are verified in parallel processes, so instances must be picklable.
    """

    @abstractmethod
    def verify_pair(self, pair: TextPair, impostors_x: Sequence[str], impostors_y: Sequence[str]) -> Prediction:
        """Verify one pair (X, Y), given the impostors of X and those of Y."""

    def config(self) -> Dict:
        """The hyperparameters, logged with the evaluation."""
        return asdict(self) if is_dataclass(self) else {}

    def predict(self, pairs: Sequence[TextPair], impostors: Dict[str, List[str]], jobs: int = 1) -> List[Prediction]:
        """Verify all pairs.

        :param impostors: text id -> impostors
        :param jobs: parallel processes (0: all cores)
        :return: the predictions in the order of ``pairs``
        """
        missing = sorted({tid for p in pairs for tid in p.text_ids} - set(impostors))
        if missing:
            raise ValueError(f"{len(missing)} texts have no impostors, e.g., {missing[:3]}.")
        impostors_x = [impostors[p.text_ids[0]] for p in pairs]
        impostors_y = [impostors[p.text_ids[1]] for p in pairs]
        if jobs == 1:
            return list(map(self.verify_pair, pairs, impostors_x, impostors_y))
        with ProcessPoolExecutor(max_workers=jobs if jobs > 0 else None) as pool:
            return list(pool.map(_verify_pair, repeat(self), pairs, impostors_x, impostors_y))


def _verify_pair(method: VerificationMethod, *args) -> Prediction:
    return method.verify_pair(*args)


@dataclass(frozen=True)
class ImpostorsMethod(VerificationMethod):
    """The Impostors Method. The defaults are the official settings of the task."""

    rounds: int = 100  # random feature-subset rounds (Koppel & Winter, 2014: 100)
    portion_delete: float = 0.5  # share of features removed per round (Koppel & Winter, 2014: 50%)
    top_n: int = 100_000  # most frequent space-free char n-grams (Koppel & Winter, 2014: 100,000)
    ngram_n: int = 4  # character n-gram length (Koppel & Winter, 2014: 4)
    min_tokens: int = 500  # upsample shorter texts and impostors to this many tokens (0: no upsampling)
    alpha: float = 0.05  # significance level (family-wise, Bonferroni over both directions)
    threshold: float = 0.1  # decision threshold on the score for the traditional variant
    disagreement: Literal["unanswered", "different"] = "unanswered"
    min_valid_impostors: int = 25  # fewer valid impostors -> direction cannot be tested
    max_containment: float = 0.5  # validity rule: drop near-copies (based on shared word 5-grams)
    seed: int = 42

    def __post_init__(self):
        if self.disagreement not in ("unanswered", "different"):
            raise ValueError(f"disagreement must be 'unanswered' or 'different', not {self.disagreement!r}.")

    def verify_pair(self, pair: TextPair, impostors_x: Sequence[str], impostors_y: Sequence[str]) -> Prediction:
        (id_x, id_y), (text_x, text_y) = pair.text_ids, pair.texts
        rng = np.random.default_rng([self.seed, zlib.crc32(str(pair.id).encode("utf-8"))])
        kept_x, dropped_x = filter_impostors(impostors_x, [text_x, text_y], self.max_containment)
        kept_y, dropped_y = filter_impostors(impostors_y, [text_x, text_y], self.max_containment)

        # TF-IDF over [X, Y, impostors of X..., impostors of Y...]
        texts = [text_x, text_y, *(impostors_x[i] for i in kept_x), *(impostors_y[i] for i in kept_y)]
        corpus = [upsample(normalize(t), self.min_tokens, rng) for t in texts]
        matrix = make_vectorizer(self.top_n, self.ngram_n).fit_transform(corpus).toarray().astype(np.float32)
        imps_x = list(range(2, 2 + len(kept_x)))
        imps_y = list(range(2 + len(kept_x), len(corpus)))

        # "xy": X disputed, Y candidate against the impostors of Y; "yx": the other way round
        wins, p_values = {}, {}
        for name, disputed, candidate, imps in (("xy", 0, 1, imps_y), ("yx", 1, 0, imps_x)):
            if len(imps) < self.min_valid_impostors:
                wins[name] = p_values[name] = None
                continue
            wins[name] = self._count_wins(matrix, disputed, [candidate, *imps], rng)
            p = binomtest(wins[name], self.rounds, 1 / (1 + len(imps)), alternative="greater").pvalue
            p_values[name] = min(1.0, 2 * p)  # Bonferroni over the two directions

        # strict: the pair is only answered if both directions could be tested
        valid = all(w is not None for w in wins.values())
        if not valid:
            score, value_test, value_threshold = 0.5, 0.5, 0.5
        else:
            score = float(np.mean([w / self.rounds for w in wins.values()]))
            value_threshold = 1.0 if score > self.threshold else 0.0
            value_test = self._test_decision(list(p_values.values()))

        return Prediction(
            id=pair.id, score=score, decisions={"test": value_test, "threshold": value_threshold}, valid=valid,
            impostors_used={id_x: kept_x, id_y: kept_y},
            impostors_dropped={id_x: dropped_x, id_y: dropped_y},
            details={"wins": wins, "p_values": p_values},  # per direction; p-values are Bonferroni-corrected
        )

    def _count_wins(self, matrix: np.ndarray, disputed: int, rows: List[int], rng: np.random.Generator) -> int:
        """Rounds in which ``rows[0]`` (the candidate) is more similar to ``disputed`` than all other rows."""
        n_features = matrix.shape[1]
        n_keep = max(1, round(n_features * (1 - self.portion_delete)))
        won = 0
        for _ in range(self.rounds):
            keep = rng.choice(n_features, size=n_keep, replace=False)
            sims = minmax_similarity(matrix[disputed, keep], matrix[np.ix_(rows, keep)])
            won += int(sims[0] > sims[1:].max())
        return won

    def _test_decision(self, p_values: List[float]) -> float:
        """1 if both directions reject H0, 0 if neither does, 0.5 (or 0, see ``disagreement``) otherwise."""
        rejects = [p < self.alpha for p in p_values]
        if all(rejects):
            return 1.0
        if not any(rejects):
            return 0.0
        return 0.5 if self.disagreement == "unanswered" else 0.0
