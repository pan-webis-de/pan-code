"""Step 0 of ``impostor-cli run``: takes the pairs apart and asks an approach for impostors, one text at a time.

- The pairs are dissolved into single texts, sorted by the hash of the text. Neither the order of the collection nor
  the order of the ``generate`` calls reveals which texts form a pair (in the order of the input, they would be
  neighbours).
- A ``CollectionImpostorGenerator`` additionally gets the texts at ``IMPOSTOR_COLLECTION``, treated in the same way.
- Ids, labels and the pairs themselves are never passed on.
"""
import time
from typing import Dict, List, Optional, Sequence, Tuple

from pan27_impostors.generator import (
    CollectionImpostorGenerator, ImpostorGenerationError, ImpostorGenerator, check_rules,
)
from pan27_impostors.io import PathLike, load_jsonl, sha256, texts_from_pairs
from pan27_impostors.settings import COLLECTION_VARIABLE

N_IMPOSTORS = 25  # impostors per text, fixed by the task (Koppel & Winter, 2014: 25)


def dissolve_pairs(pairs: List[Dict]) -> List[Tuple[str, str]]:
    """The (text id, text) of all texts in the pairs, each once, in an order that is unrelated to the pairs."""
    return sorted(texts_from_pairs(pairs).items(), key=lambda item: (sha256(item[1]), item[0]))


def load_collection(path: PathLike) -> List[str]:
    """The texts at ``path``: a .jsonl file (or a directory with pairs.jsonl or a single .jsonl file).

    Every line has a ``"text"``, or a ``"pair"`` of texts, so that a dataset of the task can be used as is.
    """
    texts: List[str] = []
    for record in load_jsonl(path, "pairs.jsonl"):
        if "text" not in record and "pair" not in record:
            raise ValueError(f"Every line of the collection {path} needs a 'text' or a 'pair', got {sorted(record)}.")
        texts.extend(record["pair"] if "pair" in record else [record["text"]])
    if not texts:
        raise ValueError(f"The collection {path} is empty.")
    return texts


def generate_impostors(generator: ImpostorGenerator, pairs: List[Dict], n: int = N_IMPOSTORS,
                       collection: Optional[Sequence[str]] = None) -> Tuple[List[Dict], Dict]:
    """Run an approach on all texts of the pairs.

    :param collection: in-domain texts, required by (and only passed to) a ``CollectionImpostorGenerator``
    :return: one record per text (``{"id", "text_sha256", "seconds", "impostors"}``) and the timing of the run
    """
    check_rules(type(generator))
    texts = dissolve_pairs(pairs)
    start = time.perf_counter()

    fit_seconds = None
    if isinstance(generator, CollectionImpostorGenerator):
        if collection is None:
            raise ImpostorGenerationError(f"{type(generator).__name__} needs a collection ({COLLECTION_VARIABLE}).")
        generator.fit(tuple(sorted(set(collection), key=sha256)))
        fit_seconds = time.perf_counter() - start

    records = []
    for text_id, text in texts:
        text_start = time.perf_counter()
        try:
            impostors = ImpostorGenerator.__call__(generator, text, n)
        except ImpostorGenerationError as e:
            raise ImpostorGenerationError(f"Text {text_id}: {e}") from e
        records.append({"id": text_id, "text_sha256": sha256(text),
                        "seconds": round(time.perf_counter() - text_start, 3), "impostors": impostors})
    return records, {"total_seconds": round(time.perf_counter() - start, 3), "fit_seconds": fit_seconds}
