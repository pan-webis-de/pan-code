"""Authorship verification measures as used at PAN (Kestemont et al., 2020; Bevendorff et al., 2021).

Decisions are 1 (same author), 0 (different author) or 0.5 (unanswered).
"""
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def brier(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Complement of the Brier score (higher is better)."""
    y, s = np.asarray(y_true, float), np.clip(np.asarray(scores, float), 0, 1)
    return float(1 - np.mean((s - y) ** 2))


def c_at_1(y_true: Sequence[int], values: Sequence[float]) -> float:
    """Peñas & Rodrigo (2011): rewards leaving hard cases unanswered over answering them wrongly."""
    y, v = np.asarray(y_true, float), np.asarray(values, float)
    n = len(y)
    answered = v != 0.5
    n_correct = int(np.sum(v[answered] == y[answered]))
    n_unanswered = int(np.sum(~answered))
    return float((n_correct + n_unanswered * n_correct / n) / n) if n else 0.0


def _confusion(y_true, values):
    y, v = np.asarray(y_true, float), np.asarray(values, float)
    tp = int(np.sum((y == 1) & (v == 1)))
    fp = int(np.sum((y == 0) & (v == 1)))
    fn = int(np.sum((y == 1) & (v == 0)))
    tn = int(np.sum((y == 0) & (v == 0)))
    nu = int(np.sum(v == 0.5))
    return tp, fp, fn, tn, nu


def f05u(y_true: Sequence[int], values: Sequence[float]) -> float:
    """Bevendorff et al. (2020): F0.5 that counts unanswered pairs as false negatives."""
    tp, fp, fn, _, nu = _confusion(y_true, values)
    denominator = 1.25 * tp + 0.25 * (fn + nu) + fp
    return float(1.25 * tp / denominator) if denominator else 0.0


def decision_measures(y_true: Sequence[int], values: Sequence[float]) -> Dict[str, float]:
    """Precision, recall, F1 and accuracy on answered pairs; c@1 and F0.5u on all pairs."""
    tp, fp, fn, tn, nu = _confusion(y_true, values)
    answered = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / answered) if answered else 0.0,
        "c@1": c_at_1(y_true, values),
        "f05u": f05u(y_true, values),
        "coverage": float(answered / (answered + nu)) if answered + nu else 0.0,
    }


def evaluate_predictions(predictions: List[Dict], truth: Dict[str, bool]) -> Dict[str, float]:
    """Evaluate predictions.jsonl records against ``truth`` (pair id -> same author).

    ``auc`` and ``brier`` use the continuous ``score``; all other measures are reported once for the
    hypothesis-test decisions (prefix ``test_``) and once for the threshold decisions (``threshold_``).
    ``*_overall`` is the PAN mean of AUC, c@1, F0.5u, F1 and Brier.
    """
    by_id = {p["id"]: p for p in predictions}
    missing = [pid for pid in truth if pid not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} pairs have no prediction, e.g. {missing[:3]}.")
    ids = list(truth)
    y = [int(bool(truth[i])) for i in ids]
    scores = [by_id[i]["score"] for i in ids]

    result: Dict[str, float] = {"auc": auc(y, scores), "brier": brier(y, scores)}
    for rule in ("test", "threshold"):
        values = [by_id[i][f"value_{rule}"] for i in ids]
        measures = decision_measures(y, values)
        for k, v in measures.items():
            result[f"{rule}_{k}"] = v
        parts = [result["auc"] or 0.0, measures["c@1"], measures["f05u"], measures["f1"], result["brier"]]
        result[f"{rule}_overall"] = float(np.mean(parts))

    used = sum(n for p in predictions for n in p["impostors_used"].values())
    dropped = sum(n for p in predictions for d in p["impostors_dropped"].values() for n in d.values())
    result["pairs"] = len(ids)
    result["pairs_without_valid_impostors"] = int(sum(not by_id[i]["valid"] for i in ids))
    result["share_impostors_dropped"] = float(dropped / (used + dropped)) if used + dropped else 0.0
    return result


NO_ENTRY = "no entry"


def group_fields(pairs: List[Dict]) -> List[str]:
    """All fields that occur in the ``groups`` of any pair."""
    return sorted({field for p in pairs for field in (p.get("groups") or {})})


def group_value(pair: Dict, field: str) -> str:
    """The pair's value of a groups field as a string; NO_ENTRY if the pair has no (or an empty) value."""
    value = (pair.get("groups") or {}).get(field)
    return NO_ENTRY if value is None or value == "" else str(value)


def evaluate_by_group(predictions: List[Dict], pairs: List[Dict], fields: Sequence[str]) -> Dict[str, Dict]:
    """field -> value -> the measures of :func:`evaluate_predictions` on the pairs with this value.

    Pairs without the field form the group NO_ENTRY (listed last). Measures that need both classes (AUC) are None
    for groups with same-author or different-author pairs only.
    """
    result = {}
    for field in fields:
        buckets = defaultdict(dict)
        for p in pairs:
            buckets[group_value(p, field)][p["id"]] = bool(p["same"])
        result[field] = {}
        for value in sorted(buckets, key=lambda v: (v == NO_ENTRY, v)):
            truth = buckets[value]
            measures = evaluate_predictions(predictions, truth)
            measures["same_author_pairs"] = sum(truth.values())
            result[field][value] = measures
    return result


def impostor_statistics(texts: Dict[str, str], impostors: Dict[str, List[str]]) -> Dict[str, float]:
    """Descriptive statistics of the submitted impostors (independent of the verification)."""
    ratios = [len(i.split()) / max(1, len(text.split())) for tid, text in texts.items() for i in impostors.get(tid, [])]
    return {"median_impostor_length_ratio": float(np.median(ratios)) if ratios else 0.0}
