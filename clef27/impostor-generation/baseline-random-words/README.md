# Random-Words Baseline for PAN'27 Impostor Generation

This baseline generates impostors by sampling English words from an empirical unigram distribution
([wordfreq](https://pypi.org/project/wordfreq/)) and formatting them as pseudo-sentences of the same length
as the input text. The impostors have plausible word frequencies but no syntax, topic or style. It is a lower
bound, and the smallest working example of a submission.

## Build your own impostor generator

1. Copy this directory into your own git repository.
2. In `generator.py`, replace the class with your own subclass of `pan27_impostors.ImpostorGenerator`:
   implement `generate(text, n, text_id=None)` (return `n` impostor documents) and, if you need in-domain
   material, `fit(collection)` (all texts of the dataset, called once before generation).
3. Add your dependencies to `requirements.txt`. The `Dockerfile` builds on the base image
   `ghcr.io/pan-webis-de/pan27-impostors-method:<version>`, which contains the Impostors Method (it runs in your
   container and calls your generator) and the spot-check data at `/spot-check-dataset`. For a GPU image, see
   `../baseline-llm-paraphrase/Dockerfile`.

Rules: impostors must not be (near-)copies of the pair's texts (they are dropped, see
`../impostors-method/README.md`), and your software runs without internet access.

## Run it locally

Three options, from quickest to closest to TIRA:

1. **Virtual environment**

   ```
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ../impostors-method wordfreq
   ../run-local.sh .
   ```

2. **DevContainer**: open this directory in VS Code (or another DevContainer-compatible IDE) and choose
   *Reopen in Container*. The container is built from this directory's `Dockerfile`, i.e., you develop in the
   same environment that TIRA runs. Inside, run
   `impostors-method run --generator generator.py --input /spot-check-dataset --output-directory run`.

3. **Docker**, exactly as TIRA runs it (no network). From `clef27/impostor-generation/`:

   ```
   # only if the base image is not on ghcr.io yet (otherwise Docker pulls it): build it locally
   ./impostors-method/build-docker.sh

   docker build -t my-impostors baseline-random-words
   docker run --rm --network none -v "$PWD/runs/docker:/out" my-impostors \
       impostors-method run --generator /generator.py --input /spot-check-dataset --output-directory /out
   ```

   The image contains a copy of `generator.py`: rebuild after changes, or mount the file while developing,
   e.g. `docker run … -v "$PWD/baseline-random-words/generator.py:/generator.py:ro" …`.

## Evaluate your run

You can evaluate your runs yourself on every dataset with labels, i.e., the spot-check dataset and the training
data (the labels of the test data stay hidden on TIRA). The evaluation re-runs the fixed Impostors Method with the
official settings on your logged impostors (`impostors.jsonl`) and compares the decisions with `truth.jsonl`, exactly
as the TIRA evaluator does. It writes `evaluation.json` (all measures, plus per-group measures with `--group-by all`),
`evaluation.prototext` (what the TIRA leaderboard shows) and the re-computed `predictions.jsonl`.

1. **Virtual environment**: `../run-local.sh` already evaluates after the run. To evaluate an existing run:

   ```
   impostors-method evaluate --truth ../spot-check-dataset --run ../runs/baseline-random-words/run \
       --output-directory ../runs/baseline-random-words/evaluation --jobs 0
   ```

2. **DevContainer**: `impostors-method evaluate --truth /spot-check-dataset --run run --output-directory evaluation`.

3. **Docker**, with the evaluator image that TIRA uses (the base image of your submission). From
   `clef27/impostor-generation/`, for the run from option 3 above:

   ```
   docker run --rm --network none \
       -v "$PWD/runs/docker:/input-run:ro" -v "$PWD/runs/docker-evaluation:/out" \
       ghcr.io/pan-webis-de/pan27-impostors-method:0.3.1 \
       impostors-method evaluate --truth /spot-check-dataset --run /input-run --output-directory /out --jobs 0
   ```

   For the training data, also mount the dataset directory (with `pairs.jsonl` and `truth.jsonl`), e.g.
   `-v "$PWD/path/to/train:/dataset:ro"`, and pass `--truth /dataset`.

`truth.jsonl` and `pairs.jsonl` must contain the same pairs as the run. Check `logged_text_hashes_consistent` and
`run_predictions_consistent` in `evaluation.json`: both should be `true`.

To compare your generator with the baselines (or several versions of your own), evaluate each run on the same
dataset and put them in one table:

```
impostors-method compare ../runs/*/evaluation                      # or --format markdown / csv
impostors-method compare ../runs/*/evaluation --measure auc --measure test_overall --sort-by auc
```

```
run                       test_overall  threshold_overall    auc  brier  ...
baseline-retrieval-based         0.748              0.664  0.870  0.854  ...
baseline-random-words            0.697              0.726  0.790  0.825  ...
```

With Docker, add `-v "$PWD/runs:/runs:ro"` and run `impostors-method compare /runs/*/evaluation` in the evaluator image
(quote the command, e.g. `sh -c 'impostors-method compare /runs/*/evaluation'`, so the container expands the `*`).

## Submit to TIRA (TODO)

We use [TIRA](https://www.tira.io) for submissions. TIRA builds the Docker image from your repository, checks it
on the spot-check dataset, and uploads it. Make sure your client is up to date (`pip3 install --upgrade tira`)
and run `tira-cli verify-installation`. Then (remove `--dry-run` once it works):

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0'
```

The task and dataset ids above are placeholders until the task is set up on TIRA. Contact the PAN team on
Discord or TIRA if you have problems; we are happy to help.
