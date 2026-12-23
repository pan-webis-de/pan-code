"""The evaluator, ``impostor-cli evaluate``. It consists of two independent, exchangeable steps:

1. :meth:`Evaluator.predict`: pairs + impostors -> predictions, with a ``VerificationMethod`` (default: the official
   ``ImpostorsMethod``). Sees no labels.
2. :meth:`Evaluator.score`: predictions + truth -> measures, with a list of ``Metric`` (default: the PAN measures).
   Sees no texts and no impostors.

::

    evaluator = Evaluator(method=ImpostorsMethod(rounds=50), metrics=[AUC(), F1()])
    predictions = evaluator.predict(data.pairs, data.impostors)
    measures = evaluator.score(predictions, data.truth)
"""
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from pan27_impostors.generation import N_IMPOSTORS
from pan27_impostors.io import (
    PathLike, load_impostors, load_jsonl, find_pairs, load_labelled_pairs, sha256,
)
from pan27_impostors.method import ImpostorsMethod, Prediction, TextPair, VerificationMethod
from pan27_impostors.metrics import OFFICIAL_METRICS, Metric

NO_ENTRY = "no entry"


class Evaluator:
    def __init__(self, method: Optional[VerificationMethod] = None, metrics: Optional[Sequence[Metric]] = None):
        self.method = method if method is not None else ImpostorsMethod()
        self.metrics = list(metrics) if metrics is not None else [metric() for metric in OFFICIAL_METRICS]

    # ------------------------------------------------------------------ step 1
    def predict(self, pairs: Sequence[TextPair], impostors: Dict[str, List[str]], jobs: int = 1) -> List[Prediction]:
        """Verify all pairs with the method, given the impostors (text id -> impostors)."""
        return self.method.predict(pairs, impostors, jobs=jobs)

    # ------------------------------------------------------------------ step 2
    def score(self, predictions: Sequence[Prediction], truth: Sequence[Dict]) -> Dict:
        """Compute the metrics on the pairs in ``truth`` (records of truth.jsonl: ``{"id", "same", ...}``)."""
        by_id = {p.id: p for p in predictions}
        missing = [t["id"] for t in truth if t["id"] not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} pairs have no prediction, e.g., {missing[:3]}.")
        labels = [int(bool(t["same"])) for t in truth]
        predictions = [by_id[t["id"]] for t in truth]

        measures: Dict = {}
        for metric in self.metrics:
            measures.update(metric.compute(labels, predictions))

        used = sum(len(kept) for p in predictions for kept in p.impostors_used.values())
        dropped = sum(len(d) for p in predictions for reasons in p.impostors_dropped.values() for d in reasons.values())
        measures["pairs"] = len(predictions)
        measures["pairs_without_valid_impostors"] = sum(not p.valid for p in predictions)
        # do not default to 0.0, because that would be misleading if there are no impostors at all
        measures["share_impostors_dropped"] = float(dropped / (used + dropped)) if used + dropped else None 
        return measures

    def score_by_group(self, predictions: Sequence[Prediction], truth: Sequence[Dict], fields: Sequence[str]) -> Dict:
        """field -> value -> the measures on the pairs that have this value in their ``groups``.

        Pairs without the field form the group "no entry" (listed last). AUC is None for groups with same-author or
        different-author pairs only.
        """
        result: Dict = {}
        for field in fields:
            groups = defaultdict(list)
            for t in truth:
                value = (t.get("groups") or {}).get(field)
                groups[NO_ENTRY if value is None or value == "" else str(value)].append(t)
            result[field] = {
                value: {**self.score(predictions, groups[value]),
                        "same_author_pairs": sum(bool(t["same"]) for t in groups[value])}
                for value in sorted(groups, key=lambda v: (v == NO_ENTRY, v))}
        return result


@dataclass(frozen=True)
class EvaluationData:
    """The three inputs of the evaluator: pairs, truth and impostors."""

    pairs: List[TextPair]  # without labels
    truth: List[Dict]  # records of truth.jsonl, without texts
    impostors: Dict[str, List[str]]  # text id -> impostors
    records: List[Dict]  # records of impostors.jsonl

    @classmethod
    def load(cls, path: PathLike, pairs: Optional[PathLike] = None, truth: Optional[PathLike] = None,
             impostors: Optional[PathLike] = None, n_impostors: int = N_IMPOSTORS) -> "EvaluationData":
        """Load the inputs from ``path``, which is either

        - a directory with pairs.jsonl, truth.jsonl and impostors.jsonl.gz, or
        - a .json file with the paths ``{"pairs": …, "truth": …, "impostors": …}`` (relative to that file).

        ``pairs``, ``truth`` and ``impostors`` replace the respective path, e.g., if the impostors are elsewhere.
        """
        path = Path(path)
        paths = {"pairs": None, "truth": None, "impostors": None}
        if path.is_dir():
            paths.update(pairs=find_pairs(path), truth=path, impostors=path)
        elif path.suffix == ".json" and path.is_file():
            with open(path, encoding="utf-8") as f:
                listed = json.load(f)
            if not isinstance(listed, dict) or not set(listed) <= set(paths):
                raise ValueError(f"{path} must be a JSON object with the keys {', '.join(paths)}.")
            paths.update({key: path.parent / value for key, value in listed.items()})
        else:
            raise ValueError(f"{path} is neither a directory nor a .json file that lists the paths of the inputs.")
        paths.update({k: v for k, v in (("pairs", pairs), ("truth", truth), ("impostors", impostors)) if v is not None})
        for key in ("truth", "impostors"):
            if paths[key] is None:
                raise ValueError(f"{path} contains no path for '{key}'.")

        labelled = load_labelled_pairs(paths["truth"], paths["pairs"])
        if any(not isinstance(p.get("groups") or {}, dict) for p in labelled):
            raise ValueError('\'groups\' in truth.jsonl must be an object, e.g., {"topic": "…"}.')
        records = load_jsonl(paths["impostors"], "impostors.jsonl")
        data = cls(
            pairs=[TextPair(p["id"], tuple(p["text_ids"]), tuple(p["pair"])) for p in labelled],
            truth=[{k: v for k, v in p.items() if k not in ("pair", "text_ids")} for p in labelled],
            impostors=load_impostors(records), records=records)
        data._check(n_impostors)
        return data

    @property
    def texts(self) -> Dict[str, str]:
        return {tid: text for p in self.pairs for tid, text in zip(p.text_ids, p.texts)}

    @property
    def impostor_ids(self) -> Dict[str, List[str]]:
        """Text id -> ids of its impostors, in the order of ``impostors``."""
        return {r["id"]: r["impostor_ids"] for r in self.records}

    @property
    def group_fields(self) -> List[str]:
        """All fields that occur in the ``groups`` of any pair."""
        return sorted({field for t in self.truth for field in (t.get("groups") or {})})

    def _check(self, n: int) -> None:
        """Every text needs exactly ``n`` impostors, all strings."""
        for tid in self.texts:
            if tid not in self.impostors:
                raise ValueError(f"No impostors for text {tid}.")
            found = self.impostors[tid]
            if len(found) != n or not all(isinstance(i, str) for i in found):
                raise ValueError(f"Text {tid} needs exactly {n} impostors (strings), found {len(found)}.")

    def statistics(self) -> Dict:
        """Descriptive statistics of the impostors and integrity checks, independent of the method and the metrics."""
        texts = self.texts
        ratios = [len(i.split()) / max(1, len(text.split())) for tid, text in texts.items() for i in self.impostors[tid]]
        seconds = [r["seconds"] for r in self.records if "seconds" in r]
        return {
            "median_impostor_length_ratio": float(np.median(ratios)) if ratios else 0.0,
            "mean_generation_seconds_per_text": sum(seconds) / len(seconds) if seconds else None,
            # False: the impostors were generated for other texts with the same ids (e.g., another dataset version)
            "logged_text_hashes_consistent": all(
                r.get("text_sha256") in (None, sha256(texts[r["id"]])) for r in self.records if r["id"] in texts),
        }
