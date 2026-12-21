# Impostors Method and Evaluator for PAN'27 Impostor Generation

This package contains the reference **Impostors Method** ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/epdf/10.1002/asi.22954)), the **interface for impostor
generators**, and the **evaluator** of the task. All submissions use the same, fixed method; only the impostor
generator differs.

Participants run their generator through it, locally (`pip install -e .`) or in Docker: the image
`ghcr.io/pan-webis-de/pan27-impostors-method` contains this package and the spot-check data at
`/spot-check-dataset`; submissions build on it, and [TIRA](https://www.tira.io) uses it as the evaluator.

```
pip install -e .          # from this directory
impostors-method --help
```

## Plugging in a generator

```python
from pan27_impostors import ImpostorGenerator

class MyGenerator(ImpostorGenerator):
    def __init__(self, seed: int = 42):            # constructor arguments: --generator-args '{"seed": 1}'
        super().__init__(seed=seed)                # provides self.rng (numpy Generator)

    def fit(self, collection):                     # optional: all texts of the dataset (id -> text), called once
        ...

    def generate(self, text, n, text_id=None):     # called on the spot, once per text
        return [...]                               # n impostor documents

    def describe(self):                            # optional: metadata logged with the impostors
        return {"model": "…"}
```

`ImpostorGenerator` is an abstract base class: `generate` is required (a subclass without it cannot be
instantiated), `fit` and `describe` are optional. The method calls `generator(text, n, text_id)`, which runs
`generate` and raises `ImpostorGenerationError` if the result is not a list of exactly `n` strings. Raise
`ImpostorGenerationError` yourself if your generator cannot produce impostors for a text.

`impostors-method run --generator path/to/generator.py` loads the class (`file.py:ClassName` if the file
defines more than one), calls `fit` with all texts of the pairs, and then, pair by pair, calls `generate` for
every text it has no impostors for yet. Generation runs in the main process (so a GPU model is loaded once);
the scoring runs in parallel with `--jobs`.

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

A direction with fewer than 2 valid impostors (`--min-valid-impostors`) cannot be tested; if either direction cannot be tested, the pair
stays unanswered (both decisions 0.5).

Why: an impostor that copies the text itself or its partner text would decide the pair by itself (it forces
a different-author decision) instead of acting as a plausible alternative author.

## Fixed settings

These are the defaults, and the task uses them. Every setting is a CLI option, so you can experiment with
other values locally.

| Option | Default | Note |
|---|---|---|
| `--n-impostors` | 25 | impostors per text ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/epdf/10.1002/asi.22954)) |
| `--rounds` | 100 | |
| `--portion-delete` | 0.5 | share of features removed per round |
| `--top-n` | 100000 | most frequent char n-grams |
| `--ngram-n` | 4 | character n-gram length |
| `--min-tokens` | 500 | shorter texts are bootstrapped to 500 tokens ([Bevendorff et al., 2019](https://aclanthology.org/N19-1068/)); 0 turns it off |
| `--alpha` | 0.05 | family-wise over both directions |
| `--threshold` | 0.1 | for `value_threshold` |
| `--disagreement` | unanswered | or `different`: what the test decides when the directions disagree |
| `--max-containment` | 0.5 | validity rule |
| `--min-valid-impostors` | 2 | fewer valid impostors after the validity rule: the direction cannot be tested |
| `--seed` | 42 | results are deterministic per pair |

## Commands

```
# Run the Impostors Method with a generator: writes predictions.jsonl, impostors.jsonl, config.json
impostors-method run --generator generator.py --input pairs.jsonl --output-directory run/ --jobs 0

# Evaluate a run (what TIRA does): re-runs the method on run/impostors.jsonl, writes evaluation.json/.prototext
impostors-method evaluate --pairs pairs.jsonl --truth truth.jsonl --run run/ --output-directory evaluation/ --jobs 0

# Compare several evaluated runs (e.g., your generator and the baselines) in one table
impostors-method compare runs/*/evaluation --format markdown

# Choose a threshold on labelled data (e.g., the training set) for the traditional variant
impostors-method tune-threshold --truth truth.jsonl --predictions run/predictions.jsonl --objective accuracy
```

All input files (`pairs.jsonl`, `truth.jsonl`, `impostors.jsonl`) may be gzip-compressed, recognised by their content,
not their name: `pairs.jsonl.gz` as published on Zenodo works, and so does a compressed file stored as `pairs.jsonl`.

`pairs.jsonl` lines look like `{"id", "text_ids": [a, b], "pair": [text_a, text_b]}`; `truth.jsonl` holds the labels
only, `{"id", "same", ...}`, and `evaluate` joins both by `id` (both must contain the same pairs). `--pairs` defaults to a
`pairs.jsonl` next to the truth file.

`truth.jsonl` may contain a pair-level `"groups": {"dataset": "blog", "topic": "…", …}`. `evaluate --group-by topic`
(repeatable; `--group-by all` for every field that occurs) adds the measures per value under `"groups"` in
`evaluation.json`, e.g. `groups.topic.Technology.auc`; pairs without the field are reported under `"no entry"`. The
grouped measures are not written to `evaluation.prototext`, so the TIRA leaderboard keeps the overall measures. `text_ids` is optional, so earlier PAN authorship verification datasets work as
they are.

`compare` reads the `evaluation.json` of each given directory and prints one row per run (named after the directory,
or its parent for `runs/<name>/evaluation`), best first by `--sort-by` (default `test_overall`). `--measure` (repeatable)
chooses the columns, `--format` is `text`, `markdown` or `csv`. It warns if the runs were evaluated on different
numbers of pairs: only compare runs on the same dataset. On TIRA, every run is evaluated on its own and the leaderboard
does this comparison.

`evaluate` re-runs the Impostors Method with the official settings on the impostors logged by `run`, so
changes to the method inside a submission have no effect. `run_predictions_consistent` reports whether the
run's own predictions.jsonl matches the re-run (if not, the run used other settings or a modified method;
the score is unaffected), `logged_text_hashes_consistent` whether the logged
`text_sha256` values match the evaluated texts (if not, impostors were generated for other texts with the same
ids, e.g., another dataset version).

Each line of impostors.jsonl records the text id, `text_sha256`, the generator class, its arguments, `n`,
the generator's `describe()` metadata, the generation time in `seconds` (measured by the base class around
each `generate` call) and the impostors.

From Python:

```python
from pan27_impostors import ImpostorsMethod, ImpostorsMethodConfig, load_generator

method = ImpostorsMethod(ImpostorsMethodConfig())
generator = load_generator("generator.py")
results, impostors = method.verify(pairs, texts, generator)   # texts: id -> text
print(results[0].score, results[0].value_test, results[0].p_values)
```

## Measures

| Measure | Computed on |
|---|---|
| `auc`, `brier` (1 − Brier score) | `score` |
| `{test,threshold}_precision`, `_recall`, `_f1`, `_accuracy` | answered pairs |
| `{test,threshold}_c@1`, `_f05u` | all pairs, unanswered pairs count as in PAN (c@1: [Peñas & Rodrigo, 2011](https://aclanthology.org/P11-1142.pdf)) |
| `{test,threshold}_coverage` | share of answered pairs |
| `{test,threshold}_overall` | mean of AUC, c@1, F0.5u, F1 and Brier (as in PAN AV) |
| `share_impostors_dropped`, `pairs_without_valid_impostors`, `median_impostor_length_ratio` | diagnostics of the impostors |
| `mean_generation_seconds_per_text` | efficiency of the generator (from impostors.jsonl) |
| `run_predictions_consistent`, `logged_text_hashes_consistent` | integrity checks of the run |

## Docker (organizers)

The image `ghcr.io/pan-webis-de/pan27-impostors-method` is tagged with the package version (`version` in
`pyproject.toml` = `__version__` in `pan27_impostors/__init__.py`) and as `latest`. Tags are not updated
automatically: the version tag is created by `build-docker.sh`, and `latest` only moves when you push again.
The baseline Dockerfiles, and therefore participants' submissions, pin the version (`...:0.3.1`), so that every
submission keeps the Impostors Method it was built with.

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
