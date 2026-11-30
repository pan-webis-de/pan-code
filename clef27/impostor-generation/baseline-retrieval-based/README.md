# Retrieval-Based Impostor Baseline (Koppel & Winter, 2014) for PAN'27 Impostor Generation

[Koppel & Winter's (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954) *on-the-fly*
impostors. For every text:

1. **Queries:** 50 queries of 3–5 random medium-frequency words of the text.
2. **Universe:** the top 25 documents of each query, retrieved with BM25 from a local index.
3. **Impostors:** the 250 documents most similar to the text (space-free character 4-gram TF-IDF, min-max
   similarity) are the potential impostors, of which _n_ = 25 are drawn at random. Retrieved documents are
   truncated to the length of the text.

[Koppel & Winter (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954) queried a web search
engine. Submissions run without internet access, so this baseline searches a local
[PyTerrier](https://pyterrier.readthedocs.io/) index instead: by default a random sample of about 100,000
[MS MARCO](https://microsoft.github.io/msmarco/) documents (web pages, at least 300 words, the first 2,000 words
stored), drawn from the first 1 GB of the MS MARCO document collection. The impostors are web text, so they usually
differ from the texts in genre.

| File | What |
|---|---|
| `generator.py` | The impostor generator |
| `build_index.py` | Builds the index from a corpus |
| `trec2jsonl.py` | Converts MS MARCO documents (TREC format) to the corpus format of `build_index.py` |

## Build the index

Needs Java 11+ (macOS: `brew install openjdk`, then set `JAVA_HOME`). In this directory:

```
pip install "pyterrier[java]" click
curl -s -H "X-Ms-Version: 2019-12-12" https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docs.trec.gz | head -c 1000000000 | gunzip 2>/dev/null | ../.venv/bin/python trec2jsonl.py > msmarco-1gb.jsonl
./build_index.py index        # -> index/ (about 0.5 GB)
```

The `curl` line downloads only the first 1 GB of `msmarco-docs.trec.gz` (8.5 GB) and converts its ~377,000
documents to `msmarco-1gb.jsonl` (one `{"docno": ..., "text": ...}` per line; about 2.7 GB). `gunzip` stops at the
cut and `trec2jsonl.py` skips the incomplete last document. `build_index.py` then indexes a deterministic random
sample of the documents with at least 300 words (about 99,000). `index/index_info.json` records how the index was
built, and the generator logs it with the impostors.

**Other corpora:**

```
./build_index.py index --n-docs 20000                 # smaller index
./build_index.py index --jsonl my-corpus.jsonl        # your own documents: {"docno": ..., "text": ...} per line
./build_index.py index --dataset msmarco-document     # any ir_datasets corpus (pip install ir_datasets);
                                                      # msmarco-document: all MS MARCO documents, 8.5 GB download
```

## Run it locally

From `clef27/impostor-generation`:

```
pip install -e impostors-method "pyterrier[java]"
./run-local.sh baseline-retrieval-based     # -> runs/baseline-retrieval-based/{run,evaluation}
```

The generator takes these arguments (`--generator-args` of `impostors-method run`):

| Argument | Default | What |
|---|---|---|
| `index` | `index/` next to `generator.py` | The index, i.e., the corpus the impostors come from |
| `wmodel` | `"BM25"` | Terrier retrieval model, e.g. `"DPH"`, `"PL2"`, `"TF_IDF"`, `"DirichletLM"` |
| `n_queries` | `50` | Queries per text |
| `results_per_query` | `25` | Retrieved documents per query |
| `n_potential_factor` | `10.0` | Potential impostors: _n_ × factor (Koppel & Winter: 250 / 25) |

For example, another index and retrieval model:

```
impostors-method run --generator baseline-retrieval-based/generator.py \
    --generator-args '{"index": "path/to/index", "wmodel": "DPH"}' \
    --input spot-check-dataset/pairs.jsonl --output-directory runs/retrieval-dph/run --jobs 0
```

## Submit to TIRA (TODO)

The index is copied into the Docker image, so build it before the submission. `.dockerignore` keeps the corpus
(`*.jsonl`) out of the build. The Terrier versions are pinned in the `Dockerfile`, so the container runs without
internet access. Note that `index/` is in `.gitignore`: check that `tira-cli` includes it in the image.

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0'
```

See `../baseline-random-words/README.md` for details on the format and the submission.

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
- [Nguyen, T., et al. (2016)](https://arxiv.org/abs/1611.09268). MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. CoCo@NIPS.
