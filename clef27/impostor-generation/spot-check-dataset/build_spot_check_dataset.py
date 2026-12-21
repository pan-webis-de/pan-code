#!/usr/bin/env python3
"""Builds the spot-check dataset from public-domain Project Gutenberg books (NLTK's gutenberg corpus).

The dataset is unbalanced (several texts per author etc.). 
However, it only checks that submissions run and write valid output, so its scores are not meaningful.

    pip install nltk click
    python3 -c 'import nltk; nltk.download("gutenberg")'
    ./build_spot_check_dataset.py .

Writes pairs.jsonl (inputs, without labels) and truth.jsonl (labels, without texts; joined by the pair id). The output is deterministic for a given --seed.
"""
import json
import random
import re
import uuid
from pathlib import Path

import click

# prose authors with the books we sample excerpts from
AUTHORS = {
    "Jane Austen": ["austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt"],
    "G. K. Chesterton": ["chesterton-ball.txt", "chesterton-brown.txt", "chesterton-thursday.txt"],
    "Maria Edgeworth": ["edgeworth-parents.txt"],
    "Herman Melville": ["melville-moby_dick.txt"],
    "Sarah Cone Bryant": ["bryant-stories.txt"],
    "Thornton W. Burgess": ["burgess-busterbrown.txt"],
    "Lewis Carroll": ["carroll-alice.txt"],
}
# genre of each book, for the pair-level "groups" of truth.jsonl (left out of a pair whose books differ in genre)
GENRES = {
    "austen-emma.txt": "novel", "austen-persuasion.txt": "novel", "austen-sense.txt": "novel",
    "chesterton-ball.txt": "novel", "chesterton-brown.txt": "short stories", "chesterton-thursday.txt": "novel",
    "edgeworth-parents.txt": "children's stories", "melville-moby_dick.txt": "novel",
    "bryant-stories.txt": "children's stories", "burgess-busterbrown.txt": "children's stories",
    "carroll-alice.txt": "children's stories",
}


def pair_groups(book_x: str, book_y: str) -> dict:
    groups = {"dataset": "spot-check"}
    if GENRES[book_x] == GENRES[book_y]:
        groups["genre"] = GENRES[book_x]
    return groups


SAME_AUTHOR_PAIRS = ["Jane Austen"] * 4 + ["G. K. Chesterton"] * 4 + ["Maria Edgeworth", "Herman Melville"]
N_DIFFERENT_AUTHOR_PAIRS = 10


class ExcerptSampler:
    """Draws non-overlapping, paragraph-aligned excerpts of at least ``min_words`` words."""

    def __init__(self, rng: random.Random, min_words: int):
        from nltk.corpus import gutenberg

        self.rng, self.min_words = rng, min_words
        self.paragraphs, self.used = {}, {}
        for books in AUTHORS.values():
            for book in books:
                raw = gutenberg.raw(book)
                paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", raw)]
                # skip front matter and headings (short paragraphs)
                start = max(1, len(paragraphs) // 20)
                self.paragraphs[book] = [p for p in paragraphs[start:] if len(p.split()) >= 8 and "_" not in p[:3]]
                self.used[book] = set()

    def sample(self, book: str) -> str:
        paragraphs = self.paragraphs[book]
        for _ in range(1000):
            i = self.rng.randrange(len(paragraphs))
            j, words = i, 0
            while j < len(paragraphs) and words < self.min_words:
                words += len(paragraphs[j].split())
                j += 1
            span = set(range(i, j))
            if words >= self.min_words and not span & self.used[book]:
                self.used[book] |= span
                return "\n\n".join(paragraphs[i:j])
        raise RuntimeError(f"Could not sample another excerpt from {book}.")


@click.command()
@click.argument("output_directory", type=Path, default=Path("."))
@click.option("--seed", type=int, default=27, show_default=True)
@click.option("--min-words", type=int, default=600, show_default=True)
def main(output_directory: Path, seed: int, min_words: int):
    rng = random.Random(seed)
    sampler = ExcerptSampler(rng, min_words)
    new_id = lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4))

    texts, pairs = [], []

    def add_text(author: str, book: str) -> str:
        texts.append({"id": new_id(), "text": sampler.sample(book), "author": author, "book": book})
        return texts[-1]["id"]

    for author in SAME_AUTHOR_PAIRS:
        books = AUTHORS[author]
        book_x, book_y = rng.sample(books, 2) if len(books) > 1 else (books[0], books[0])
        pairs.append(((add_text(author, book_x), add_text(author, book_y)), True, [author, author]))
    for _ in range(N_DIFFERENT_AUTHOR_PAIRS):
        a, b = rng.sample(sorted(AUTHORS), 2)
        pairs.append(((add_text(a, rng.choice(AUTHORS[a])), add_text(b, rng.choice(AUTHORS[b]))), False, [a, b]))

    by_id = {t["id"]: t for t in texts}
    rng.shuffle(pairs)
    output_directory.mkdir(parents=True, exist_ok=True)
    with open(output_directory / "pairs.jsonl", "w", encoding="utf-8") as inputs, \
            open(output_directory / "truth.jsonl", "w", encoding="utf-8") as truth:
        for (x, y), same, authors in pairs:
            pair_id = new_id()
            record = {"id": pair_id, "text_ids": [x, y], "pair": [by_id[x]["text"], by_id[y]["text"]]}
            inputs.write(json.dumps(record, ensure_ascii=False) + "\n")
            books = [by_id[x]["book"], by_id[y]["book"]]
            labels = {"id": pair_id, "same": same, "groups": pair_groups(*books), "authors": authors, "sources": books}
            truth.write(json.dumps(labels, ensure_ascii=False) + "\n")
    click.echo(f"Wrote {len(pairs)} pairs ({len(texts)} texts) to {output_directory}")


if __name__ == "__main__":
    main()
