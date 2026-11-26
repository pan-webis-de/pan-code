"""Reading and writing the task's file formats."""
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

PathLike = Union[str, Path]


def resolve_jsonl(path: PathLike, preferred_name: Optional[str] = None) -> Path:
    """Return a single .jsonl file for ``path``.

    ``path`` may be a file or a directory. For a directory, ``preferred_name`` is used if it exists,
    otherwise the directory must contain exactly one ``*.jsonl`` file.
    """
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist.")
    if preferred_name and (path / preferred_name).is_file():
        return path / preferred_name
    candidates = sorted(path.glob("*.jsonl"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *.jsonl file in {path}"
            + (f" (or a file called {preferred_name})" if preferred_name else "")
            + f", found {[c.name for c in candidates]}."
        )
    return candidates[0]


def load_jsonl(path: PathLike, preferred_name: Optional[str] = None) -> List[Dict]:
    file = resolve_jsonl(path, preferred_name)
    records = []
    with open(file, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{file}:{line_number} is not valid JSON: {e}") from e
    return records


def write_jsonl(records: Iterable[Dict], file: PathLike) -> None:
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_prototext(measures: Dict[str, float], file: PathLike) -> None:
    """Write measures in TIRA's evaluation.prototext format."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        for key, value in measures.items():
            f.write(f'measure {{\n  key: "{key}"\n  value: "{value}"\n}}\n')


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_pairs(records: List[Dict], source: str) -> List[Dict]:
    for p in records:
        if "id" not in p or "pair" not in p or len(p["pair"]) != 2:
            raise ValueError(f"Every line of {source} needs an 'id' and a 'pair' with two texts, got keys {sorted(p)}.")
        if "text_ids" not in p:  # e.g., earlier PAN authorship verification datasets
            p["text_ids"] = [sha256(t) for t in p["pair"]]
    return records


def load_pairs(path: PathLike) -> List[Dict]:
    """Load the inputs, pairs.jsonl: ``{"id", "text_ids": [x, y], "pair": [text_x, text_y]}``.

    ``text_ids`` is optional (derived from the texts if missing), so earlier PAN AV datasets can be used as is.
    """
    return _normalize_pairs(load_jsonl(path, "pairs.jsonl"), "pairs.jsonl")


def load_truth(path: PathLike) -> List[Dict]:
    """Load truth.jsonl: like pairs.jsonl plus ``"same": bool``."""
    records = _normalize_pairs(load_jsonl(path, "truth.jsonl"), "truth.jsonl")
    if any("same" not in p for p in records):
        raise ValueError("Every line of truth.jsonl needs a 'same' field.")
    return records


def texts_from_pairs(pairs: List[Dict]) -> Dict[str, str]:
    texts = {}
    for p in pairs:
        for text_id, text in zip(p["text_ids"], p["pair"]):
            if texts.setdefault(text_id, text) != text:
                raise ValueError(f"Text id {text_id} is used for two different texts.")
    return texts


def load_impostors(records: List[Dict]) -> Dict[str, List[str]]:
    """Text id -> impostors from the records of impostors.jsonl (``{"id", "impostors": [str, ...], ...}``)."""
    impostors = {}
    for r in records:
        if "id" not in r or "impostors" not in r:
            raise ValueError(f"Every line of impostors.jsonl needs 'id' and 'impostors', got {sorted(r.keys())}.")
        if not isinstance(r["impostors"], list):
            raise ValueError(f"'impostors' of text {r['id']} must be a list of strings.")
        if r["id"] in impostors:
            raise ValueError(f"Text {r['id']} appears more than once in impostors.jsonl.")
        impostors[r["id"]] = r["impostors"]
    return impostors
