"""Reading and writing the task's file formats."""
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

PathLike = Union[str, Path]

GZIP_MAGIC = b"\x1f\x8b"


def is_gzip(file: PathLike) -> bool:
    """Whether ``file`` is gzip-compressed, judged by its first two bytes (not by its name)."""
    with open(file, "rb") as f:
        return f.read(2) == GZIP_MAGIC


def open_text(file: PathLike):
    """Open ``file`` for reading as UTF-8 text, decompressing it if it is gzip-compressed.

    The check uses the content, so a compressed file works whatever it is called: ``pairs.jsonl.gz`` as
    published on Zenodo, but also a compressed file stored as ``pairs.jsonl`` (e.g., by a TIRA import).
    """
    if is_gzip(file):
        return gzip.open(file, "rt", encoding="utf-8")
    return open(file, encoding="utf-8")


def resolve_jsonl(path: PathLike, preferred_name: Optional[str] = None) -> Path:
    """Return a single .jsonl file for ``path``.

    ``path`` may be a file or a directory. For a directory, ``preferred_name`` is used if it exists,
    otherwise the directory must contain exactly one ``*.jsonl`` file. Gzip-compressed files are accepted as well:
    ``preferred_name + ".gz"`` and ``*.jsonl.gz`` (and see :func:`open_text`).
    """
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist.")
    if preferred_name:
        for name in (preferred_name, preferred_name + ".gz"):
            if (path / name).is_file():
                return path / name
    candidates = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.jsonl.gz"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *.jsonl (or *.jsonl.gz) file in {path}"
            + (f" (or a file called {preferred_name})" if preferred_name else "")
            + f", found {[c.name for c in candidates]}."
        )
    return candidates[0]


def load_jsonl(path: PathLike, preferred_name: Optional[str] = None) -> List[Dict]:
    file = resolve_jsonl(path, preferred_name)
    records = []
    with open_text(file) as f:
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
    """Write one JSON object per line; gzip-compressed if ``file`` ends with ``.gz`` (no timestamp in the header)."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.suffix == ".gz":
        with open(file, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    with open(file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


IMPOSTORS_FILE = "impostors.jsonl.gz"  # written by ``run``; gzip-compressed because it holds every impostor


def write_prototext(measures: Dict[str, float], file: PathLike) -> None:
    """Write measures in TIRA's evaluation.prototext format."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        for key, value in measures.items():
            f.write(f'measure {{\n  key: "{key}"\n  value: "{value}"\n}}\n')


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def impostor_id(generator: str, generator_args: Dict, text_id: str, position: int, impostor: str) -> str:
    """Unique per impostor; the impostor alone is not, as it can occur twice in a list or come from several generators."""
    return sha256(json.dumps([generator, generator_args, text_id, position, impostor], sort_keys=True))[:16]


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
    """Load truth.jsonl: ``{"id", "same": bool, ...}``, one line per pair.

    The labels only, without the texts (those are in pairs.jsonl, see :func:`load_labelled_pairs`). Truth files
    that also contain the texts (``"pair"``, as in earlier versions of the task's data) are accepted as well.
    """
    records = load_jsonl(path, "truth.jsonl")
    for p in records:
        if "id" not in p or "same" not in p:
            raise ValueError(f"Every line of truth.jsonl needs an 'id' and a 'same' field, got keys {sorted(p)}.")
    ids = [p["id"] for p in records]
    if len(set(ids)) != len(ids):
        raise ValueError("truth.jsonl contains a pair id more than once.")
    return records


def find_pairs(path: PathLike) -> Optional[Path]:
    """pairs.jsonl (or pairs.jsonl.gz) in the directory ``path`` (or next to the file ``path``), if it exists."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    for name in ("pairs.jsonl", "pairs.jsonl.gz"):
        if (directory / name).is_file():
            return directory / name
    return None


def load_labelled_pairs(truth_path: PathLike, pairs_path: Optional[PathLike] = None) -> List[Dict]:
    """Join the texts of pairs.jsonl with the labels of truth.jsonl by pair id (in the order of the truth file).

    ``pairs_path`` defaults to a pairs.jsonl next to the truth file. Without one, the truth file itself must
    contain the texts (old format). Both files must contain exactly the same pair ids.
    """
    truth = load_truth(truth_path)
    pairs_path = pairs_path if pairs_path is not None else find_pairs(truth_path)
    if pairs_path is None:
        if all("pair" in p for p in truth):
            return _normalize_pairs(truth, "truth.jsonl")
        raise ValueError("truth.jsonl contains no texts: pass the texts (pairs.jsonl) as well, e.g., with --pairs.")

    pair_records = load_pairs(pairs_path)
    pairs = {p["id"]: p for p in pair_records}
    if len(pairs) != len(pair_records):
        raise ValueError("pairs.jsonl contains a pair id more than once.")
    truth_ids = {p["id"] for p in truth}
    if truth_ids != set(pairs):
        missing, extra = sorted(truth_ids - set(pairs)), sorted(set(pairs) - truth_ids)
        raise ValueError(f"pairs.jsonl and truth.jsonl contain different pairs: {len(missing)} only in the truth "
                         f"(e.g., {missing[:3]}), {len(extra)} only in the pairs (e.g., {extra[:3]}).")
    labelled = []
    for t in truth:
        p = pairs[t["id"]]
        if "pair" in t and list(t["pair"]) != list(p["pair"]):
            raise ValueError(f"Pair {t['id']} has different texts in pairs.jsonl and truth.jsonl.")
        labelled.append({**t, **p, "same": t["same"]})
    return labelled


def texts_from_pairs(pairs: List[Dict]) -> Dict[str, str]:
    texts = {}
    for p in pairs:
        for text_id, text in zip(p["text_ids"], p["pair"]):
            if texts.setdefault(text_id, text) != text:
                raise ValueError(f"Text id {text_id} is used for two different texts.")
    return texts


def load_impostors(records: List[Dict]) -> Dict[str, List[str]]:
    """Text id -> impostors from the records of impostors.jsonl (``{"id", "impostors", "impostor_ids", ...}``)."""
    impostors = {}
    for r in records:
        if not {"id", "impostors", "impostor_ids"} <= set(r):
            raise ValueError(f"Every line of impostors.jsonl needs 'id', 'impostors' and 'impostor_ids', got {sorted(r)}.")
        if not isinstance(r["impostors"], list):
            raise ValueError(f"'impostors' of text {r['id']} must be a list of strings.")
        if r["id"] in impostors:
            raise ValueError(f"Text {r['id']} appears more than once in impostors.jsonl.")
        impostors[r["id"]] = r["impostors"]
    return impostors
