---
configs:
- config_name: inputs
  data_files:
  - split: train
    path: ["pairs.jsonl"]
- config_name: truths
  data_files:
  - split: train
    path: ["truth.jsonl"]

tira_configs:
  resolve_inputs_to: "."
  resolve_truths_to: "."
  default_upload_name: "spot_check"
  baseline:
    link: https://github.com/pan-webis-de/pan-code/tree/master/clef27/impostor-generation/baseline-random-words
    command: impostors-method run --generator /generator.py --input $inputDataset/pairs.jsonl --output-directory $outputDir --jobs 0
    format:
      name: ["*.jsonl"]
      config: {"required_fields":["id"],"minimum_lines":3}
  input_format:
    name: "*.jsonl"
    config: {"required_fields":["id","text_ids","pair"],"minimum_lines":3,"max_size_mb":150}
  truth_format:
    name: "*.jsonl"
    config: {"required_fields":["id","same"],"minimum_lines":3}
  evaluator:
    image: ghcr.io/pan-webis-de/pan27-impostors-method:0.3.1
    command: impostors-method evaluate --pairs $inputDataset/pairs.jsonl --truth $inputDataset/truth.jsonl --run $inputRun --output-directory $outputDir --jobs 0 --group-by all
---

# Impostor Generation 2027: Spot Check Dataset

This dataset is intended to spot check submissions for the Impostor Generation task at [PAN 2027](https://pan.webis.de/clef27/pan27-web/impostor-generation.html).
It is **tiny** (20 pairs, 40 texts): before [TIRA](https://www.tira.io) accepts a code submission, it runs the software on this dataset to make sure that it builds,
runs without internet access, and writes its outputs in the expected format. The scores on this dataset are not meaningful.

Upload this to TIRA via (remove the `--dry-run` argument after a first test):

```
tira-cli dataset-submission --path spot-check-dataset --task impostor-generation-panclef-2027 --split train --dry-run
```

The task id above is a placeholder until the task is set up on TIRA.

## Contents

- `pairs.jsonl`: the inputs, one pair per line: `{"id": "…", "text_ids": ["…", "…"], "pair": ["text 1", "text 2"]}`.
- `truth.jsonl`: the labels only, one pair per line, joined with `pairs.jsonl` by `id`:
  `{"id": "…", "same": true, "groups": {"dataset": "spot-check", "genre": "novel"}, "authors": ["…", "…"], "sources": ["…", "…"]}`.
  Only the evaluator reads this file (together with `pairs.jsonl`). `groups` holds what both texts of a pair share
  (`genre` is missing if the two books differ in genre); the evaluator reports the measures per value with `--group-by`.

10 pairs are same-author, 10 different-author. Each text is an excerpt of at least 600 words. Same-author
excerpts come from different books where available.

| Data | Where |
|---|---|
| Spot-check dataset (this directory) | this repository |
| Training data | Zenodo (link will be added) |
| Test data | hidden, only on TIRA |

## Source and license

All excerpts are taken from public-domain books of [Project Gutenberg](https://www.gutenberg.org/) as
distributed with [NLTK](https://www.nltk.org/)'s [`gutenberg` corpus](https://www.nltk.org/nltk_data/) (Austen, Chesterton, Edgeworth, Melville, Bryant, Burgess, Carroll),
so they can be shared freely. To regenerate the files (deterministic):

```
pip install nltk click
python3 -c 'import nltk; nltk.download("gutenberg")'
./build_spot_check_dataset.py .
```
