# impostor-cli: Base Classes, Impostors Method and Evaluator for PAN'27 Impostor Generation

This package contains the **base classes for approaches** (impostor generators), the command line interface
**`impostor-cli`**, the reference **Impostors Method** ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/epdf/10.1002/asi.22954)), and the **evaluator** of the task. All submissions
use the same, fixed method; only the approach differs.

It is used locally (`pip install -e .`) or in Docker: the image `ghcr.io/pan-webis-de/pan27-impostors-method` contains
this package and the spot-check data at `/spot-check-dataset`; submissions build on it, and [TIRA](https://www.tira.io)
uses it as the evaluator.

```
pip install -e .          # from this directory
impostor-cli --help
```

| Module | What | Who changes it |
|---|---|---|
| `generator.py` | `ImpostorGenerator`, `CollectionImpostorGenerator`: what an approach is and what it sees | participants extend it |
| `generation.py` | takes the pairs apart and calls the approach with one text at a time | nobody |
| `features.py` | features, `minmax_similarity`, `sample_most_similar`: shared by the method and the baselines | nobody (approaches may import it) |
| `method.py` | step 1: `VerificationMethod`, `ImpostorsMethod` | organizers |
| `metrics.py` | step 2: `Metric` and the PAN measures | organizers |
| `evaluator.py` | `Evaluator`: runs both steps | nobody |
| `settings.py` | environment variables → parameters of approaches and methods | nobody |
| `registry.py` | finds approaches, methods and metrics in all installed packages | nobody |

## Approaches

```python
from pan27_impostors import ImpostorGenerator

class MyLLMApproach(ImpostorGenerator):
    def __init__(self, temperature: float = 1.0, seed: int = 42):   # optional; IMPOSTOR_TEMPERATURE, IMPOSTOR_SEED
        super().__init__(seed=seed)                                 # provides self.rng (numpy Generator)

    def generate(self, text, n):                                    # required, called once per text
        return [...]                                                # n impostor documents

    def describe(self):                                             # optional: metadata logged with the impostors
        return {"model": "…"}
```

**The base class states what an approach gets to see:**

| Base class | `generate(text, n)` | `fit(collection)` |
|---|---|---|
| `ImpostorGenerator` | one text | – |
| `CollectionImpostorGenerator` | one text | the distinct texts at `IMPOSTOR_COLLECTION`, without ids and in an order unrelated to any pairs |

**Everything specific to an approach is an environment variable**, one per constructor parameter: `IMPOSTOR_` + its name
in upper case. The value is converted to the parameter's annotated type; `impostor-cli list` shows all variables with their
defaults. The variables that are set are logged as `generator_args` (parameters whose name contains `key`, `token`, `secret`
or `password` are hidden). A variable that the approach does not know only causes a warning.

`IMPOSTOR_COLLECTION` is required by every `CollectionImpostorGenerator`: a `.jsonl` file (optionally gzip-compressed) with a `"text"` or a
`"pair"` of texts per line, or a directory with `pairs.jsonl`, so it can be the dataset itself or, e.g., the training data.
`config.json` logs the path and how many texts of the collection also occur in the input.

An approach becomes available by its class name when its package names it in `pyproject.toml` (complete example:
[`../baseline-random-words`](../baseline-random-words)):

```toml
[project.entry-points."pan27_impostors.approaches"]
MyLLMApproach = "my_llm_approach:MyLLMApproach"
```

### Checking the rules (organizers)

Enforced by the framework (`RuleViolation`, when the class is defined and again before it runs):

- `generate` has exactly the parameters `text` and `n`, so an approach cannot ask for the other text, a pair id or a text id.
- Using a collection of texts must be declared by extending `CollectionImpostorGenerator`; `fit` on any other approach is
  an error. `impostor-cli list` shows for every installed approach what it sees, and `run` logs it in `config.json`.
- Methods marked `@final` (`__call__`, `sees`) cannot be overridden.
- The order of the `generate` calls and of the collection depends only on the texts, so it does not reveal the pairs.

**Python cannot enforce everything**, because the approach runs in the same process. Check in the code of a submission
that it does not

- read the input file (`$inputDataset`) or inspect `sys.argv` or the call stack,
- keep earlier texts between `generate` calls to look for the partner of a text, or
- (`CollectionImpostorGenerator`) try to work out which text of the collection is the partner. If the collection is the
  dataset itself, it contains the partner, but nothing marks it; if it is returned as an impostor, it is dropped as a
  near-copy. With a collection from elsewhere (`texts_also_in_input: 0` in `config.json`), the partner is never seen.

### Combining all approaches (organizers)

Approaches are ordinary packages, so all submissions can be installed side by side:

```
pip install -e impostors-method path/to/team-a path/to/team-b …
impostor-cli list
for approach in TeamAApproach TeamBApproach; do ./run-local.sh $approach path/to/dataset; done
impostor-cli compare runs/*/evaluation
```

Class names and package names must be unique (`run` reports an approach name that several packages use). If two approaches
need conflicting versions of a dependency, use one environment (or their Docker images) each; the outputs have the same
format. In Python: `load_approach("TeamAApproach", seed=1)("Some text …", n=25)`.

## How a pair is verified

For a pair of texts (X, Y), the method runs two directions:

- **xy**: X is the disputed text, Y the candidate. In each of 100 rounds, a random half of the features
  (space-free character 4-grams, TF-IDF) is kept, and X is compared with Y and with each impostor of Y
  (min-max similarity). Y wins the round if it is more similar to X than the most similar impostor.
- **yx**: the same with X and Y swapped, using the impostors of X.

The wins are turned into two kinds of decisions:

| | Rule | Needs training? |
|---|---|---|
| `score` | share of rounds won, mean of both directions | – |
| `value_threshold` (traditional) | same author if `score > threshold` | yes, `threshold` must be chosen |
| `value_test` (hypothesis test) | under H0 ("Y is just another impostor"), Y wins a round with probability 1/(1+n). A right-tailed binomial test per direction, Bonferroni-corrected. Same author (1) if both directions reject H0 at α, different author (0) if neither does, unanswered (0.5) if they disagree. | no |

## Validity rules for impostors

Before verification, the impostors of a text are checked against both texts of the pair. An impostor is
dropped if it is

- empty,
- an exact duplicate of another impostor of the same text, or
- a near-copy of either text of the pair: more than 50% of its word 5-grams occur in that text.

A direction with fewer than `IMPOSTOR_METHOD_MIN_VALID_IMPOSTORS` valid impostors cannot be tested; if either direction cannot be tested, the pair
stays unanswered (both decisions 0.5).

Why: an impostor that copies the text itself or its partner text would decide the pair by itself (it forces
a different-author decision) instead of acting as a plausible alternative author.

## Fixed settings

These are the defaults, and the task uses them. All except the number of impostors are hyperparameters of
`ImpostorsMethod`: change them locally with `IMPOSTOR_METHOD_<NAME>`, e.g., `IMPOSTOR_METHOD_ROUNDS=50 impostor-cli evaluate …`. The separate
prefix keeps the settings of an approach from changing the evaluation.

| Hyperparameter | Default | Note |
|---|---|---|
| `--n-impostors` (option of `run` and `evaluate`) | 25 | impostors per text ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/epdf/10.1002/asi.22954)); `evaluate` rejects any other number |
| `rounds` | 100 | |
| `portion_delete` | 0.5 | share of features removed per round |
| `top_n` | 100000 | most frequent char n-grams |
| `ngram_n` | 4 | character n-gram length |
| `min_tokens` | 500 | shorter texts are bootstrapped to 500 tokens ([Bevendorff et al., 2019](https://aclanthology.org/N19-1068/)); 0 turns it off |
| `alpha` | 0.05 | family-wise over both directions |
| `threshold` | 0.1 | for `value_threshold` |
| `disagreement` | `"unanswered"` | or `"different"`: what the test decides when the directions disagree |
| `max_containment` | 0.5 | validity rule |
| `min_valid_impostors` | `IMPOSTOR_METHOD_MIN_VALID_IMPOSTORS` | default: see `impostor-cli list`; fewer valid impostors after the validity rule: the direction cannot be tested |
| `seed` | 42 | results are deterministic per pair |

## Commands

```
# Installed approaches (and what each one sees), methods and metrics
impostor-cli list

# Generate impostors with an approach: writes impostors.jsonl.gz and config.json
IMPOSTOR_TEMPERATURE=0.7 impostor-cli run MyLLMApproach dataset/ run/

# Evaluate the impostors: writes predictions.jsonl, evaluation.json, evaluation.prototext and config.json
impostor-cli evaluate INPUT evaluation/ --jobs 0

# Compare several evaluated runs (e.g., your approach and the baselines) in one table
impostor-cli compare runs/*/evaluation --format markdown

# Choose a threshold on labelled data (e.g., the training set) for the traditional variant
impostor-cli tune-threshold --truth truth.jsonl --predictions evaluation/predictions.jsonl --objective accuracy
```

The `INPUT` of `evaluate` is one of

- a directory with `pairs.jsonl`, `truth.jsonl` and `impostors.jsonl.gz`,
- a `.json` file with their paths (relative to that file):
  `{"pairs": "dataset/pairs.jsonl", "truth": "dataset/truth.jsonl", "impostors": "run/impostors.jsonl.gz"}`, or
- either of these with `--pairs`, `--truth` or `--impostors` for what is elsewhere. TIRA keeps the dataset and the run
  apart: `impostor-cli evaluate $inputDataset $outputDir --impostors $inputRun`.

All input files may be gzip-compressed, recognised by their content, not their name: `pairs.jsonl.gz` as published on
Zenodo works, and so does a compressed file stored as `pairs.jsonl`.

`pairs.jsonl` lines look like `{"id", "text_ids": [a, b], "pair": [text_a, text_b]}`; `truth.jsonl` holds the labels
only, `{"id", "same", ...}`, and `evaluate` joins both by `id` (both must contain the same pairs). `text_ids` is
optional, so earlier PAN authorship verification datasets work as they are.

`truth.jsonl` may contain a pair-level `"groups": {"dataset": "blog", "topic": "…", …}`. `evaluate --group-by topic`
(repeatable; `--group-by all` for every field that occurs) adds the measures per value under `"groups"` in
`evaluation.json`, e.g., `groups.topic.Technology.auc`; pairs without the field are reported under `"no entry"`. The
grouped measures are not written to `evaluation.prototext`, so the TIRA leaderboard keeps the overall measures.

`compare` reads the `evaluation.json` of each given directory and prints one row per run (named after the directory,
or its parent for `runs/<name>/evaluation`), best first by `--sort-by` (default `test_overall`). `--measure` (repeatable)
chooses the columns, `--format` is `text`, `markdown` or `csv`. It warns if the runs were evaluated on different
numbers of pairs: only compare runs on the same dataset.

`logged_text_hashes_consistent` in `evaluation.json` reports whether the logged `text_sha256` values match the evaluated
texts (if not, impostors were generated for other texts with the same ids, e.g., another dataset version).

`predictions.jsonl` lists for each pair the ids of the impostors that were used (`impostors_used`, per text) and dropped
(`impostors_dropped`, per text and reason). They refer to `impostor_ids` in `impostors.jsonl.gz`, whose lines also name
the generator and its arguments, so the impostors of several runs can be merged into one table and joined by id.

## Changing the evaluator

The evaluator has two independent steps, and each can be exchanged:

| Step | Input → output | Interface | Command line |
|---|---|---|---|
| 1. predict | pairs + impostors → predictions (no labels) | `VerificationMethod` | `--method NAME`, `IMPOSTOR_METHOD_*` |
| 2. score | predictions + truth → measures (no texts) | `Metric` | `--metric NAME` (repeatable), `--group-by` |

```python
from dataclasses import dataclass
from pan27_impostors import DecisionMetric, EvaluationData, Evaluator, Prediction, VerificationMethod

@dataclass(frozen=True)
class MyMethod(VerificationMethod):          # hyperparameters are fields; they are logged automatically
    rounds: int = 100

    def verify_pair(self, pair, impostors_x, impostors_y):
        return Prediction(pair.id, score=0.7, decisions={"my_rule": 1.0})

class ErrorRate(DecisionMetric):             # reported per decision rule: my_rule_error_rate
    key = "error_rate"

    def measure(self, truth, decisions):
        return float((truth != decisions).mean())

data = EvaluationData.load("dataset/", impostors="run/")
evaluator = Evaluator(MyMethod(rounds=50), [ErrorRate()])
predictions = evaluator.predict(data.pairs, data.impostors)
print(evaluator.score(predictions, data.truth))
```

To use them on the command line, register them like an approach, under `pan27_impostors.methods` and
`pan27_impostors.metrics` (see `pyproject.toml`), and run `pip install -e .` again. Tests: `pip install -e ".[test]" && pytest`.

## Measures

| Measure | Computed on |
|---|---|
| `auc`, `brier` (1 − Brier score) | `score` |
| `{test,threshold}_precision`, `_recall`, `_f1`, `_accuracy` | answered pairs |
| `{test,threshold}_c@1`, `_f05u` | all pairs, unanswered pairs count as in PAN (c@1: [Peñas & Rodrigo, 2011](https://aclanthology.org/P11-1142.pdf)) |
| `{test,threshold}_coverage` | share of answered pairs |
| `{test,threshold}_overall` | mean of AUC, c@1, F0.5u, F1 and Brier (as in PAN AV) |
| `share_impostors_dropped`, `pairs_without_valid_impostors`, `median_impostor_length_ratio` | diagnostics of the impostors |
| `mean_generation_seconds_per_text` | efficiency of the generator (from impostors.jsonl.gz) |
| `logged_text_hashes_consistent` | integrity check of the run |

## Docker (organizers)

The image `ghcr.io/pan-webis-de/pan27-impostors-method` is tagged with the package version (`version` in
`pyproject.toml` = `__version__` in `pan27_impostors/__init__.py`) and as `latest`. Tags are not updated
automatically: the version tag is created by `build-docker.sh`, and `latest` only moves when you push again.
The baseline Dockerfiles, and therefore participants' submissions, pin the version (`...:0.4.0`), so that every
submission keeps the version it was built with.

```
./build-docker.sh                 # local build for this machine (tags :<version> and :latest), no push
./build-docker.sh --push          # build for linux/amd64 (TIRA) and linux/arm64 (Apple Silicon) and push both tags
```

Releasing a new version:

1. Bump the version in `pyproject.toml` and `pan27_impostors/__init__.py`, and in the `FROM` / `COPY --from` lines
   of the baseline Dockerfiles (the script warns about Dockerfiles that refer to another version).
2. `docker login ghcr.io -u <github-user>` with a personal access token (classic) with `write:packages`;
   you need write access to the `pan-webis-de` packages.
3. `./build-docker.sh --push`. It refuses to overwrite a version that already exists on ghcr.io
   (`--force` overwrites it; avoid this once participants have built on that version).

Visibility cannot be set by Docker: new packages on ghcr.io are private. After the **first** push, an organization
admin sets the package to public once (package page on GitHub > *Package settings* > *Danger zone* >
*Change visibility* > *Public*); later pushes keep it public. Check that it can be pulled anonymously:
`docker logout ghcr.io && docker pull ghcr.io/pan-webis-de/pan27-impostors-method:<version>`. The image's
`org.opencontainers.image.source` label links the package to the `pan-code` repository.

## License and citation

MIT (see `LICENSE`): free to use, including for research. If you use this implementation or the hypothesis-test
variant of the Impostors Method in your work, please cite [Gutekunst et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/):

```bibtex
@inproceedings{gutekunst:2026,
  address =                  {Budapest, Hungary},
  author =                   {Klara M. Gutekunst and Yaron Winter and Martin Potthast},
  booktitle =                {31st Conference on Empirical Methods in Natural Language Processing (EMNLP 2026) (Findings)},
  doi =                      {10.18653/2026.findings-emnlp.164},
  month =                    oct,
  pages =                    {3473-3499},
  publisher =                {Association for Computational Linguistics},
  site =                     {Budapest, Hungary},
  title =                    {{The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives}},
  url =                      {https://aclanthology.org/2026.findings-emnlp.164/},
  year =                     2026
}
```

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/epdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Bevendorff, J., Stein, B., Hagen, M., & Potthast, M. (2019)](https://aclanthology.org/N19-1068/). Generalizing Unmasking for Short Texts. NAACL.
- [Peñas, A., & Rodrigo, A. (2011)](https://aclanthology.org/P11-1142.pdf). A Simple Measure to Assess Non-response. ACL.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
