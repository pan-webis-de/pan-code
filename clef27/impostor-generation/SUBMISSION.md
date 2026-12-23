# Build, Run and Submit Your Own Approach

For participants of PAN'27 Impostor Generation. All commands are run from `clef27/impostor-generation/` unless noted otherwise.

## Build your own approach

The smallest working example is `baseline-random-words/`:

```
baseline-random-words/
├── random_words_impostor_generator.py  # the approach: a subclass of ImpostorGenerator
├── pyproject.toml                      # makes it pip-installable and registers its name
├── requirements.txt                    # dependencies
└── Dockerfile                          # for TIRA
```

1. Copy `baseline-random-words/` into your own git repository and rename the class and its file. The file is
   named after the class in snake_case: `MyLLMApproach` is in `my_llm_approach.py`. Choose a unique name (e.g., with your
   team name), because all approaches are installed side by side: two files with the same name would overwrite each other.
2. In the renamed file, implement `generate(text, n)`, which
   returns `n` impostor documents. The base class states what your approach sees:
   - `ImpostorGenerator`: one text at a time, never the other text of the pair.
   - `CollectionImpostorGenerator`: also the in-domain texts at `IMPOSTOR_COLLECTION` (implement `fit(collection)`); only if you
     need in-domain material, see `baseline-in-domain/`.
   Every constructor parameter can be set with an environment variable, e.g., `temperature` with `IMPOSTOR_TEMPERATURE`.
   Do not hard-code paths or model names elsewhere; set fixed values for your submission with `ENV` in the `Dockerfile`.
3. In `pyproject.toml`, change the project name, the file (module) name, and the entry point:

   ```toml
   [project.entry-points."pan27_impostors.approaches"]
   MyLLMApproach = "my_llm_approach:MyLLMApproach"

   [tool.setuptools]
   py-modules = ["my_llm_approach"]     # list further files here, also with unique names
   ```

4. Add your dependencies to `requirements.txt` and change the file name in the `Dockerfile`. It builds on the base
   image `ghcr.io/pan-webis-de/pan27-impostors-method:<version>`, which contains `impostor-cli` and the spot-check data
   at `/spot-check-dataset`. For a GPU image, see `baseline-llm-huggingface/Dockerfile`.
5. Run `pip install -e .` in your directory, and your approach runs: `impostor-cli run MyLLMApproach INPUT OUTPUT`.

Keep this format: it lets us install all submissions side by side and publish them as one library.

Rules: impostors must not be (near-)copies of the pair's texts (they are dropped, see
`impostors-method/README.md`).

## Run it locally

Three options, from quickest to closest to TIRA, shown for `RandomWordsImpostorGenerator`:

1. **Virtual environment**

   ```
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e impostors-method -e baseline-random-words
   ./run-local.sh RandomWordsImpostorGenerator
   ```

2. **DevContainer**: open the directory of the approach in VS Code (or another DevContainer-compatible IDE) and choose
   *Reopen in Container*. The container is built from that directory's `Dockerfile`, i.e., you develop in the
   same environment that TIRA runs. Inside, run
   `pip install -e .` once (so that your changes take effect) and
   `impostor-cli run RandomWordsImpostorGenerator /spot-check-dataset run`.

3. **Docker**, exactly as TIRA runs it:

   ```
   # only if the base image is not on ghcr.io yet (otherwise Docker pulls it): build it locally
   ./impostors-method/build-docker.sh

   docker build -t my-impostors baseline-random-words
   docker run --rm --network none -v "$PWD/runs/docker:/out" my-impostors \
       impostor-cli run RandomWordsImpostorGenerator /spot-check-dataset /out
   ```

   The image contains a copy of your code: rebuild it after changes.

## Evaluate your run

You can evaluate your runs yourself on every dataset with labels, i.e., the spot-check dataset and the training
data (the labels of the test data stay hidden on TIRA). The evaluation runs the fixed Impostors Method with the
official settings on your impostors (`impostors.jsonl.gz`) and compares the decisions with `truth.jsonl`, exactly
as the TIRA evaluator does. It writes `predictions.jsonl`, `evaluation.json` (all measures, plus per-group measures with
`--group-by all`) and `evaluation.prototext` (what the TIRA leaderboard shows).

1. **Virtual environment**: `./run-local.sh` already evaluates after the run. To evaluate an existing run:

   ```
   impostor-cli evaluate spot-check-dataset runs/RandomWordsImpostorGenerator/evaluation \
       --impostors runs/RandomWordsImpostorGenerator/run --jobs 0
   ```

2. **DevContainer**: `impostor-cli evaluate /spot-check-dataset evaluation --impostors run`.

3. **Docker**, with the evaluator image that TIRA uses (the base image of your submission), for the run from option 3 above:

   ```
   docker run --rm --network none \
       -v "$PWD/runs/docker:/input-run:ro" -v "$PWD/runs/docker-evaluation:/out" \
       ghcr.io/pan-webis-de/pan27-impostors-method:0.4.0 \
       impostor-cli evaluate /spot-check-dataset /out --impostors /input-run --jobs 0
   ```

   For the training data, also mount the dataset directory (with `pairs.jsonl` and `truth.jsonl`), e.g.,
   `-v "$PWD/path/to/train:/dataset:ro"`, and pass `/dataset` instead of `/spot-check-dataset`.

`truth.jsonl` and `pairs.jsonl` must contain the same pairs as the run. Check `logged_text_hashes_consistent` in
`evaluation.json`: it should be `true`.

To compare your generator with the baselines (or several versions of your own), evaluate each run on the same
dataset and put them in one table:

```
impostor-cli compare runs/*/evaluation                      # or --format markdown / csv
impostor-cli compare runs/*/evaluation --measure auc --measure test_overall --sort-by auc
```

```
run                       test_overall  threshold_overall    auc  brier  ...
RetrievalBasedImpostorGenerator  0.748              0.664  0.870  0.854  ...
RandomWordsImpostorGenerator     0.697              0.726  0.790  0.825  ...
```

With Docker, add `-v "$PWD/runs:/runs:ro"` and run `impostor-cli compare /runs/*/evaluation` in the evaluator image
(quote the command, e.g., `sh -c 'impostor-cli compare /runs/*/evaluation'`, so the container expands the `*`).

## Submit to TIRA (TODO)

We use [TIRA](https://www.tira.io) for submissions. TIRA builds the Docker image from your repository, checks it
on the spot-check dataset, and uploads it. Make sure your client is up to date (`pip3 install --upgrade tira`)
and run `tira-cli verify-installation`. Then, in the directory of your approach (remove
`--dry-run` once it works):

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostor-cli run MyLLMApproach $inputDataset $outputDir'
```

The task and dataset ids above are placeholders until the task is set up on TIRA. Contact the PAN team on
Discord or TIRA if you have problems; we are happy to help.
