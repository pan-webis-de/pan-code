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
In this task, **you build the impostor generator** (your *approach*); the Impostors Method itself is fixed and the same
for everyone. An approach is a Python class that receives one text and returns _n_ impostors for it:

```python
from pan27_impostors import ImpostorGenerator

class MyLLMApproach(ImpostorGenerator):
    def generate(self, text, n):     # one text, never the other text of the pair
        return [...]                 # n impostor documents
```

Your approach is a small pip-installable package. Once it is installed, it is available by its class name:

```
impostor-cli run MyLLMApproach INPUT OUTPUT      # INPUT: pairs.jsonl, OUTPUT: impostors are saved here
impostor-cli evaluate INPUT OUTPUT               # INPUT: pairs, truth and impostors, OUTPUT: predictions and measures
```

```
                 impostor-cli run                               impostor-cli evaluate
pairs.jsonl ──► single texts ──► your approach ──► impostors ──► (1) Impostors Method ──► predictions
                (pairs are                                           + pairs.jsonl             │
                 taken apart)                                                                  ▼
                                                    truth.jsonl ─────────────────────► (2) metrics ──► measures
```

## Directory overview

| Directory | What |
|---|---|
| `impostors-method/` | `impostor-cli`: base classes for approaches, Impostors Method + evaluator (pip-installable; also the TIRA evaluator image) |
| `baseline-random-words/` | Lower-bound baseline: random English words. **Minimal example for your submission.** |
| `baseline-in-domain/` | In-domain impostors: most similar other texts of the dataset ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)) |
| `baseline-retrieval-based/` | Retrieved impostors: search (default BM25) with medium-frequency words in [ChatNoir](https://www.chatnoir.eu) (default: [MS MARCO](https://microsoft.github.io/msmarco/) documents; needs an API key and internet access, so it cannot run on TIRA; [Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)) |
| `baseline-llm-paraphrase/` | LLM paraphrases of the text as impostors ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), GPU) |
| `baseline-llm-huggingface/` | The same paraphrases from any Hugging Face chat model that you serve yourself (`transformers serve`, vLLM; GPU) |
| `baseline-llm-api/` | The same paraphrases, prompted from a hosted LLM through an OpenAI-compatible API (default: OpenAI; needs an API key and internet access, so it cannot run on TIRA) |
| `spot-check-dataset/` | Tiny public-domain dataset that TIRA uses to check that submissions run |
| `SUBMISSION.md` | How to build, run, evaluate and submit your own approach |
| `run-local.sh` | Runs an installed approach and evaluates the result locally |

Every baseline is a self-contained, pip-installable package with its own `pyproject.toml` and `Dockerfile`, because [TIRA](https://www.tira.io) builds each submission
from one directory into a container. All of them build on the base image
`ghcr.io/pan-webis-de/pan27-impostors-method` (`impostor-cli` + the spot-check data at `/spot-check-dataset`),
pinned to a version (e.g., `:0.4.0`).

## Quickstart

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e impostors-method -e baseline-random-words
impostor-cli list                                                             # installed approaches
impostor-cli run RandomWordsImpostorGenerator spot-check-dataset runs/random/run
impostor-cli evaluate spot-check-dataset runs/random/evaluation --impostors runs/random/run --jobs 0
```

`./run-local.sh RandomWordsImpostorGenerator` does the last two steps in one go. These are the two steps that TIRA runs:
`run` in your submission's container and `evaluate` in the evaluator container. Run your approach on the training data
from Zenodo the same way: `./run-local.sh MyLLMApproach path/to/train`.

Everything specific to an approach is set with environment variables, e.g., `IMPOSTOR_SEED=1 impostor-cli run …`;
`impostor-cli list` shows them. Approaches that use a collection of texts need its path:
`IMPOSTOR_COLLECTION=spot-check-dataset ./run-local.sh InDomainImpostorGenerator`.

To write your own approach, follow [Build your own approach](SUBMISSION.md#build-your-own-approach).
To develop in the same environment that TIRA runs, open a baseline directory as a DevContainer (see
[Run it locally](SUBMISSION.md#run-it-locally)). You can evaluate on the spot-check and training data yourself, also with Docker;
only the test labels stay hidden on TIRA. See [Evaluate your run](SUBMISSION.md#evaluate-your-run).
To compare your runs with the baselines on the same dataset: `impostor-cli compare runs/*/evaluation`.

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

**Impostors**, the output of `impostor-cli run` (written by the framework, not by your code):

- `impostors.jsonl.gz`: every impostor your approach returned, one line per text (gzip-compressed; read it with
  `zcat` or `gzip.open`):

  ```
  {"id": "<text id>", "text_sha256": "…", "generator": "MyLLMApproach", "generator_args": {…}, "n": 25,
   "metadata": {…}, "seconds": 1.2, "impostors": ["…", …], "impostor_ids": ["…", …]}
  ```

  `metadata` is whatever your approach's `describe()` returns (e.g., model and decoding settings); `seconds`
  is the time your approach took for this text (measured automatically). `impostor_ids` holds one id per impostor, in
  the same order: a hash of the generator, its arguments, the text id, the position and the impostor.
- `config.json`: the settings of the run, what the approach gets to see (`sees`), its `total_seconds` and the time of
  `fit` (`fit_seconds`).

**Evaluation**, the output of `impostor-cli evaluate`:

- `predictions.jsonl`: per pair the score, both decisions, the p-values and the ids of the impostors that were
  used or dropped (step 1),
- `evaluation.json` and `evaluation.prototext`: the measures (step 2),
- `config.json`: the method, its hyperparameters and the metrics.

## Rules for impostors

- Your approach returns exactly _n_ impostors per text (strings); otherwise the run stops with an
  `ImpostorGenerationError` that names the text.
- An impostor must be a text of its own. Impostors that are near-copies of either text in the pair (more
  than 50% shared word 5-grams), duplicates, or empty strings are dropped before verification. Too few valid
  impostors leave the pair unanswered.
- **Impostors for a text must be generated without looking at the other text of the same pair.** `generate` receives
  only one text, and its signature is fixed. The base class you extend states what your approach sees:
  - `ImpostorGenerator`: one text at a time, nothing else.
  - `CollectionImpostorGenerator`: additionally a collection of in-domain texts (`fit`), without any pairing. Its path is
    set with the environment variable `IMPOSTOR_COLLECTION`; it may be the dataset itself.
- Do not read the input files yourself or try to find out which texts form a pair.
- You may use any data or models that you bundle into your Docker image, and models that TIRA mounts
  (`--mount-hf-model`).
- Only the impostors influence the scores: the evaluation runs the fixed Impostors Method on `impostors.jsonl.gz` in a
  separate container, without your code.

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

See [Submit to TIRA](SUBMISSION.md#submit-to-tira-todo). In short:

```
tira-cli code-submission --dry-run --path . --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostor-cli run MyLLMApproach $inputDataset $outputDir'
```

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
