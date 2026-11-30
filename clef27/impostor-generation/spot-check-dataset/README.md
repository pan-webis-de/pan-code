# Impostor Generation 2027: Spot-Check Dataset

This is a **tiny** dataset (20 pairs, 40 texts) to *spot check* submissions, not to train or evaluate approaches.
Before [TIRA](https://www.tira.io) accepts a code submission, it runs the software on this dataset to make sure that it builds,
runs without internet access, and writes its outputs in the expected format. The scores on this dataset
are not meaningful.

| Data | Where |
|---|---|
| Spot-check dataset (this directory) | this repository |
| Training data | Zenodo (link will be added) |
| Test data | hidden, only on TIRA |

## Contents

- `pairs.jsonl`: the inputs, one pair per line: `{"id": "…", "text_ids": ["…", "…"], "pair": ["text 1", "text 2"]}`.
- `truth.jsonl`: the same pairs with labels:
  `{…, "same": true, "authors": ["…", "…"], "sources": ["…", "…"]}`. Only the evaluator reads this file.

10 pairs are same-author, 10 different-author. Each text is an excerpt of at least 600 words. Same-author
excerpts come from different books where available.

## Source and license

All excerpts are taken from public-domain books of [Project Gutenberg](https://www.gutenberg.org/) as
distributed with [NLTK](https://www.nltk.org/)'s [`gutenberg` corpus](https://www.nltk.org/nltk_data/) (Austen, Chesterton, Edgeworth, Melville, Bryant, Burgess, Carroll),
so they can be shared freely. To regenerate the files (deterministic):

```
pip install nltk click
python3 -c 'import nltk; nltk.download("gutenberg")'
./build_spot_check_dataset.py .
```
