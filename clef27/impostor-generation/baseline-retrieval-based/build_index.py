#!/usr/bin/env python3
"""Builds the PyTerrier index of documents that the retrieval-based baseline retrieves its impostors from.

Default corpus: the first 1 GB of the MS MARCO documents (web pages: title and body), converted to JSON lines with
trec2jsonl.py. Run in this directory (needs Java 11+ for PyTerrier):

    curl -s -H "X-Ms-Version: 2019-12-12" https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docs.trec.gz | head -c 1000000000 | gunzip 2>/dev/null | ../.venv/bin/python trec2jsonl.py > msmarco-1gb.jsonl
    ./build_index.py index

Of the corpus, a random sample of about --n-docs documents with at least --min-words words is indexed, each with
its first --max-words words. The sample is deterministic (a hash of the document id and --seed decides), so the same
corpus and options give the same index. Other corpora: --jsonl my-corpus.jsonl (one {"docno": ..., "text": ...}
per line) or --dataset <ir_datasets id> (e.g. msmarco-document: all MS MARCO documents, an 8.5 GB download).
"""
import hashlib
import itertools
import json
from pathlib import Path
from typing import Dict, Iterator, Optional

import click
import pyterrier as pt

META_TEXT_CHARS = 20_000  # stored text per document (Terrier meta field length)


def _documents(jsonl: Path, dataset: Optional[str]) -> Iterator[Dict[str, str]]:
    """The documents of the corpus as {"docno", "text"}."""
    if dataset:  # any ir_datasets corpus, downloaded on first use
        import ir_datasets

        for doc in ir_datasets.load(dataset).docs_iter():
            yield {"docno": doc.doc_id, "text": doc.default_text()}
    else:
        with open(jsonl, encoding="utf-8") as f:
            for line in filter(str.strip, f):
                record = json.loads(line)
                yield {"docno": str(record["docno"]), "text": record["text"]}


def _count(jsonl: Path, dataset: Optional[str]) -> int:
    if dataset:
        import ir_datasets

        return ir_datasets.load(dataset).docs_count()
    with open(jsonl, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _hash01(docno: str, seed: int) -> float:
    """Pseudo-random number in [0, 1) that depends only on the document id and the seed."""
    return int.from_bytes(hashlib.sha1(f"{seed}:{docno}".encode()).digest()[:8], "big") / 2**64


@click.command()
@click.argument("output", type=Path)
@click.option("--jsonl", type=Path, default="msmarco-1gb.jsonl", show_default=True,
              help="Corpus: .jsonl file with one {docno, text} per line.")
@click.option("--dataset", help="Corpus: ir_datasets id instead of --jsonl, e.g. msmarco-document.")
@click.option("--n-docs", type=int, default=100_000, show_default=True, help="Approximate number of documents.")
@click.option("--min-words", type=int, default=300, show_default=True, help="Skip shorter documents.")
@click.option("--max-words", type=int, default=2_000, show_default=True, help="Store only the first words.")
@click.option("--seed", type=int, default=27, show_default=True)
def main(output: Path, jsonl: Path, dataset: Optional[str], n_docs: int, min_words: int, max_words: int, seed: int):
    if not dataset and not jsonl.exists():
        raise click.UsageError(f"{jsonl} not found: create it with the curl command in README.md, or use --dataset.")

    # sampling rate: n_docs of the documents that are long enough (share estimated on the first 10,000 documents)
    probe = [len(d["text"].split()) >= min_words for d in itertools.islice(_documents(jsonl, dataset), 10_000)]
    long_enough = max(sum(probe) / max(len(probe), 1), 1e-9)
    rate = min(1.0, n_docs / (_count(jsonl, dataset) * long_enough))

    def sample() -> Iterator[Dict[str, str]]:
        for doc in _documents(jsonl, dataset):
            words = doc["text"].split()
            if len(words) >= min_words and _hash01(doc["docno"], seed) < rate:
                yield {"docno": doc["docno"], "text": " ".join(words[:max_words])[:META_TEXT_CHARS]}

    # the text is stored as metadata, so the generator gets it back with the retrieved documents
    indexer = pt.IterDictIndexer(str(output.resolve()), meta={"docno": 64, "text": META_TEXT_CHARS}, overwrite=True)
    index = pt.IndexFactory.of(indexer.index(sample()))
    n_indexed = index.getCollectionStatistics().getNumberOfDocuments()
    info = {"corpus": dataset or str(jsonl), "documents": n_indexed, "min_words": min_words,
            "max_words": max_words, "seed": seed}
    (output / "index_info.json").write_text(json.dumps(info, indent=2))  # logged by the generator
    click.echo(f"Indexed {n_indexed} documents to {output}")


if __name__ == "__main__":
    main()
