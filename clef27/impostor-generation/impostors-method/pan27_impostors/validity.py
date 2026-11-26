"""Validity rules for impostors.

An impostor is dropped before verification if it is

- empty,
- an exact duplicate of another impostor of the same text, or
- a near-copy of one of the two texts in the pair, i.e., more than ``max_containment`` of the impostor's
  word 5-grams also occur in that text.

Near-copies carry no information: an impostor that copies the text it was generated for, or the other text
of the pair, would decide the outcome by itself instead of acting as a plausible alternative author.
"""
import re
from collections import Counter
from typing import Dict, List, Sequence, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9']+")


def word_shingles(text: str, k: int = 5) -> Set[Tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def containment(impostor_shingles: Set, reference_shingles: Set) -> float:
    """Share of the impostor's shingles that also occur in the reference."""
    if not impostor_shingles:
        return 0.0
    return len(impostor_shingles & reference_shingles) / len(impostor_shingles)


def filter_impostors(
    impostors: Sequence[str], pair_texts: Sequence[str], max_containment: float = 0.5, shingle_size: int = 5
) -> Tuple[List[str], Dict[str, int]]:
    """Apply the validity rules; return the kept impostors and the number dropped per reason."""
    references = [word_shingles(t, shingle_size) for t in pair_texts]
    kept, dropped, seen = [], Counter(), set()
    for imp in impostors:
        key = " ".join(imp.lower().split())
        if not key:
            dropped["empty"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        elif any(containment(word_shingles(imp, shingle_size), ref) > max_containment for ref in references):
            dropped["near_copy_of_pair_text"] += 1
        else:
            kept.append(imp)
        seen.add(key)
    return kept, dict(dropped)
