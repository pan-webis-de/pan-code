"""Step 2 of the evaluation: metrics, given predictions and truth.

``Metric`` is the interface; the measures below are those used at PAN for authorship verification (Kestemont et al.,
2020; Bevendorff et al., 2021). To add one, extend

- ``ScoreMetric`` for a measure on the continuous score,
- ``DecisionMetric`` for a measure on the decisions, reported once per decision rule (``test_f1``, ``threshold_f1``), or
- ``Metric`` for anything else.

Decisions are 1 (same author), 0 (different author) or 0.5 (unanswered). Metrics see no texts and no impostors.
"""
from abc import ABC, abstractmethod
from typing import ClassVar, Dict, NamedTuple, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from pan27_impostors.method import Prediction


class Metric(ABC):
    @abstractmethod
    def compute(self, truth: Sequence[int], predictions: Sequence[Prediction]) -> Dict[str, Optional[float]]:
        """Measure name -> value (None if undefined).

        :param truth: 1 (same author) or 0 (different author) per pair
        :param predictions: the predictions for the same pairs, in the same order
        """


class ScoreMetric(Metric):
    """A measure on the continuous score. Implement ``measure`` and set ``key``."""

    key: ClassVar[str]

    @abstractmethod
    def measure(self, truth: np.ndarray, scores: np.ndarray) -> Optional[float]:
        ...

    def compute(self, truth, predictions):
        return {self.key: self.measure(np.asarray(truth, float), np.array([p.score for p in predictions], float))}


class DecisionMetric(Metric):
    """A measure on the decisions, computed for every decision rule. Implement ``measure`` and set ``key``."""

    key: ClassVar[str]

    @abstractmethod
    def measure(self, truth: np.ndarray, decisions: np.ndarray) -> float:
        ...

    def compute(self, truth, predictions):
        rules = predictions[0].decisions if predictions else ()
        return {f"{rule}_{self.key}": self.measure(np.asarray(truth, float),
                                                   np.array([p.decisions[rule] for p in predictions], float))
                for rule in rules}


# ---------------------------------------------------------------------- on the score
class AUC(ScoreMetric):
    key = "auc"

    def measure(self, truth, scores):
        return float(roc_auc_score(truth, scores)) if len(set(truth)) == 2 else None


class Brier(ScoreMetric):
    """Complement of the Brier score (higher is better)."""

    key = "brier"

    def measure(self, truth, scores):
        return float(1 - np.mean((np.clip(scores, 0, 1) - truth) ** 2))


# ---------------------------------------------------------------------- on the decisions
class Confusion(NamedTuple):
    tp: int
    fp: int
    fn: int
    tn: int
    unanswered: int

    @classmethod
    def of(cls, y: np.ndarray, v: np.ndarray) -> "Confusion":
        return cls(tp=int(np.sum((y == 1) & (v == 1))), fp=int(np.sum((y == 0) & (v == 1))),
                   fn=int(np.sum((y == 1) & (v == 0))), tn=int(np.sum((y == 0) & (v == 0))),
                   unanswered=int(np.sum(v == 0.5)))


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


class Precision(DecisionMetric):
    """On answered pairs."""

    key = "precision"

    def measure(self, truth, decisions):
        c = Confusion.of(truth, decisions)
        return _ratio(c.tp, c.tp + c.fp)


class Recall(DecisionMetric):
    """On answered pairs."""

    key = "recall"

    def measure(self, truth, decisions):
        c = Confusion.of(truth, decisions)
        return _ratio(c.tp, c.tp + c.fn)


class F1(DecisionMetric):
    """On answered pairs."""

    key = "f1"

    def measure(self, truth, decisions):
        precision, recall = Precision().measure(truth, decisions), Recall().measure(truth, decisions)
        return _ratio(2 * precision * recall, precision + recall)


class Accuracy(DecisionMetric):
    """On answered pairs."""

    key = "accuracy"

    def measure(self, truth, decisions):
        c = Confusion.of(truth, decisions)
        return _ratio(c.tp + c.tn, c.tp + c.fp + c.fn + c.tn)


class CAt1(DecisionMetric):
    """Peñas & Rodrigo (2011): rewards leaving hard cases unanswered over answering them wrongly."""

    key = "c@1"

    def measure(self, truth, decisions):
        c, n = Confusion.of(truth, decisions), len(truth)
        correct = c.tp + c.tn
        return float((correct + c.unanswered * correct / n) / n) if n else 0.0


class F05u(DecisionMetric):
    """Bevendorff et al. (2020): F0.5 that counts unanswered pairs as false negatives."""

    key = "f05u"

    def measure(self, truth, decisions):
        c = Confusion.of(truth, decisions)
        return _ratio(1.25 * c.tp, 1.25 * c.tp + 0.25 * (c.fn + c.unanswered) + c.fp)


class Coverage(DecisionMetric):
    """Share of answered pairs."""

    key = "coverage"

    def measure(self, truth, decisions):
        return _ratio(len(truth) - Confusion.of(truth, decisions).unanswered, len(truth))


class Overall(Metric):
    """The PAN mean of AUC, c@1, F0.5u, F1 and Brier, per decision rule."""

    def compute(self, truth, predictions):
        values = {}
        for metric in (AUC(), Brier(), CAt1(), F05u(), F1()):
            values.update(metric.compute(truth, predictions))
        rules = predictions[0].decisions if predictions else ()
        return {f"{rule}_overall": float(np.mean([values["auc"] or 0.0, values[f"{rule}_c@1"], values[f"{rule}_f05u"],
                                                  values[f"{rule}_f1"], values["brier"]]))
                for rule in rules}


OFFICIAL_METRICS = (AUC, Brier, Precision, Recall, F1, Accuracy, CAt1, F05u, Coverage, Overall)
