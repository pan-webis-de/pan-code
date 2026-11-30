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
   `ghcr.io/pan-webis-de/pan27-impostors-method`, which contains the Impostors Method (it runs in your container
   and calls your generator) and the spot-check data at `/spot-check-dataset`. For a GPU image, see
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
   # once: the base image (until it is published on ghcr.io)
   docker build -t ghcr.io/pan-webis-de/pan27-impostors-method -f impostors-method/Dockerfile .

   docker build -t my-impostors baseline-random-words
   docker run --rm --network none -v "$PWD/runs/docker:/out" my-impostors \
       impostors-method run --generator /generator.py --input /spot-check-dataset --output-directory /out
   ```

   The image contains a copy of `generator.py`: rebuild after changes, or mount the file while developing,
   e.g. `docker run … -v "$PWD/baseline-random-words/generator.py:/generator.py:ro" …`.

Then evaluate the run, e.g. `impostors-method evaluate --truth /spot-check-dataset --run run` (DevContainer) or
`impostors-method evaluate --truth spot-check-dataset --run runs/docker` (on your machine).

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
