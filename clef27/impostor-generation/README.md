# Impostor Generation 2027

Refer to [PAN's official website](https://pan.webis.de/clef27/pan27-web/impostor-generation.html) for the task details.

This directory contains code for the _Impostor Generation_ task.
You will find a reference implementation of the authorship verification system and baselines.

## Impostors Method

The Impostors Method ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)) decides whether two texts were written by the same author by asking whether they are more similar to each other than to texts of other authors (i.e., *impostor* texts).

For a pair of texts A and B, the method compares A with B and with each of B's impostors, not once but many
times, each time on a different feature representation:

1. All texts are represented as TF-IDF vectors of space-free character 4-grams.
2. In each of 100 rounds, a random half of the features is kept. On this reduced representation, A is
   compared with B and with every impostor of B (min-max similarity). B *wins* the round if it is more
   similar to A than the most similar impostor.
3. The same is done the other way around: B is compared with A and with A's impostors.
4. The results are accumulated: the *score* is the share of rounds won, averaged over both directions.
   The decision is made either with a threshold on the score (the traditional variant) or with a hypothesis
   test per direction ([Gutekunst et al., 2026](https://aclanthology.org/2026.findings-emnlp.164/); see [Evaluation](#evaluation)).

How well it works depends on the impostors.
If they are too easy to tell apart from the texts (e.g., off-topic or of another genre), B wins almost every
round even when another author wrote it; if they are too close to the texts (e.g., copies), B never wins.

## PAN Impostor Generation Task
In this task, **you build the impostor generator**; the Impostors Method itself is fixed and the same for everyone.
Your generator receives a text and returns _n_ impostors per text.

Impostors are not precomputed. Your generator is a Python class that is plugged into the Impostors Method
implementation (`impostors-method/`), which calls it on the spot whenever it needs impostors for a text:

```python
from pan27_impostors import ImpostorGenerator

class MyGenerator(ImpostorGenerator):
    def fit(self, collection):                     # optional: all texts of the dataset (id -> text), called once
        ...

    def generate(self, text, n, text_id=None):     # called once per text, on the spot
        return [...]                               # n impostor documents
```

We run the Impostors Method with your generator on pairs of texts and evaluate the authorship decisions.

```
pairs.jsonl ──► Impostors Method ──── text ───► your generator
                       ▲                              │
                       └────────── n impostors ───────┘
                       │
                       ├──► predictions.jsonl ──► evaluation (truth.jsonl)
                       └──► impostors.jsonl   (log of all generated impostors)
```

## Directory overview

| Directory | What |
|---|---|
| `impostors-method/` | Reference Impostors Method + evaluator (pip-installable; also the TIRA evaluator image) |
| `baseline-random-words/` | Lower-bound baseline: random English words. **Minimal example for your submission.** |
| `baseline-in-domain/` | In-domain impostors: most similar other texts of the dataset ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)) |
| `baseline-retrieval-based/` | Retrieved impostors: search (default BM25) with medium-frequency words in a local index (default: [MS MARCO](https://microsoft.github.io/msmarco/) sample; [Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)) |
| `baseline-llm-paraphrase/` | LLM paraphrases of the text as impostors ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), GPU) |
| `spot-check-dataset/` | Tiny public-domain dataset that TIRA uses to check that submissions run |
| `run-local.sh` | Runs a generator with the Impostors Method and evaluates the result locally |

Every baseline is a self-contained directory with its own `Dockerfile`, because [TIRA](https://www.tira.io) builds each submission
from one directory into a container that runs without internet access. All of them build on the base image
`ghcr.io/pan-webis-de/pan27-impostors-method` (the Impostors Method + the spot-check data at `/spot-check-dataset`),
pinned to a version (e.g. `:0.3.1`).

## Quickstart

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e impostors-method wordfreq
./run-local.sh baseline-random-words spot-check-dataset
```

To develop in the same environment that TIRA runs, open a baseline directory as a DevContainer (see
`baseline-random-words/README.md`).

Run your generator on the training data from Zenodo the same way:
`./run-local.sh my-generator path/to/train`.

`run-local.sh` runs both steps that TIRA runs: (1) the Impostors Method with your generator (`impostors-method run`,
your submission's container) and (2) the evaluation against `truth.jsonl` (`impostors-method evaluate`, the evaluator
container). You can evaluate on the spot-check and training data yourself, also with Docker; only the test labels stay
hidden on TIRA. See [Evaluate your run](baseline-random-words/README.md#evaluate-your-run).
To compare your runs with the baselines on the same dataset: `impostors-method compare runs/*/evaluation`.

## Data formats

**Input** `pairs.jsonl` (one pair per line, no labels; `text_ids` is optional):

```
{"id": "…", "text_ids": ["…", "…"], "pair": ["text 1", "text 2"]}
```

**Truth** `truth.jsonl` (hidden on TIRA, included in the training data): the labels only, joined with the input by `id`:

```
{"id": "…", "same": true, "groups": {"dataset": "…", "topic": "…"}, "authors": ["…", "…"], "sources": ["…", "…"]}
```

`groups` holds what both texts of a pair share (dataset, topic, genre, …); the evaluation also reports the measures
per value of each of these fields (`--group-by`), with pairs that lack a field under `"no entry"`.

**Output** of a run (written by `impostors-method run`, not by your code):

- `predictions.jsonl`: per pair the score, both decisions and the p-values,
- `impostors.jsonl`: every impostor your generator returned, one line per text:

  ```
  {"id": "<text id>", "text_sha256": "…", "generator": "MyGenerator", "generator_args": {…}, "n": 25,
   "metadata": {…}, "seconds": 1.2, "impostors": ["…", …]}
  ```

  `metadata` is whatever your generator's `describe()` returns (e.g., model and decoding settings); `seconds`
  is the time your generator took for this text (measured automatically).
- `config.json`: the settings of the run, its `total_seconds` and the time of your generator's `fit` (`fit_seconds`).

## Rules for impostors

- Your generator returns exactly _n_ impostors per text (strings); otherwise the run stops with an
  `ImpostorGenerationError` that names the text.
- An impostor must be a text of its own. Impostors that are near-copies of either text in the pair (more
  than 50% shared word 5-grams), duplicates, or empty strings are dropped before verification. Too few valid
  impostors leave the pair unanswered.
- `generate` receives only one text. Impostors for a text must be generated without looking at the other text of the same pair.
- You may use the texts of the dataset as a whole (passed to `fit`), any data or models that you bundle into your Docker
  image, and models that TIRA mounts (`--mount-hf-model`). There is no internet access during the run.
- The official evaluation re-runs the fixed Impostors Method on the logged impostors (`impostors.jsonl`), so
  only the impostors influence the scores.

## Evaluation

For each pair, the Impostors Method reports a score (share of rounds the candidate beats all impostors) and
two decisions:

- **Hypothesis test** (no training; [Gutekunst et al., 2026](https://aclanthology.org/2026.findings-emnlp.164.pdf)): a binomial test per direction against the chance rate 1/(1+_n_),
  Bonferroni-corrected, α = 0.05. Both directions significant → same author; neither → different author;
  disagreement → unanswered.
- **Threshold** (traditional Impostors Method): same author if the score is above a fixed threshold (0.1).

We report AUC and Brier on the score, and precision, recall, F1, accuracy, c@1 and F0.5u for both kinds of
decisions, plus the PAN mean (`*_overall`) and diagnostics on the impostors. See `impostors-method/README.md`.

## Submission (TODO)

See `baseline-random-words/README.md`. In short:

```
tira-cli code-submission --dry-run --path . --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0'
```

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
