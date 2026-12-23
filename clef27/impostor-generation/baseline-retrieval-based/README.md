# Retrieval-Based Impostor Baseline (Koppel & Winter, 2014) for PAN'27 Impostor Generation

[Koppel & Winter's (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954) *on-the-fly*
impostors. For every text:

1. **Queries:** 50 queries of 3–5 random medium-frequency words of the text.
2. **Universe:** the top 25 documents of each query, retrieved with BM25 from the search engine
   [ChatNoir](https://www.chatnoir.eu). Documents with fewer than 300 words are skipped.
3. **Impostors:** the 250 documents most similar to the text (space-free character 4-gram TF-IDF, min-max
   similarity) are the potential impostors, of which _n_ = 25 are drawn at random. Retrieved documents are
   truncated to the length of the text.

By default, the documents are web pages from [MS MARCO](https://microsoft.github.io/msmarco/) (V1). The impostors are web
text, so they usually differ from the texts in genre. Markup is removed and the text is mapped to ASCII, as the Impostors
Method does anyway.

**This baseline needs internet access during the run, so it cannot run on TIRA.** The queries (words of the texts) are sent
to ChatNoir.

| File | What |
|---|---|
| `retrieval_based_impostor_generator.py` | The approach, `RetrievalBasedImpostorGenerator` |
| `chatnoir_client.py` | Requests to the [ChatNoir API](https://www.chatnoir.eu/docs/api-general), with retries and a cache |
| `test_retrieval.py` | Tests against a local stand-in for ChatNoir (`pip install -e ".[test]" && pytest`) |

## Run it locally

[Request an API key](https://www.chatnoir.eu/apikey/) and set it as `CHATNOIR_KEY`. From `clef27/impostor-generation`:

```
pip install -e impostors-method -e baseline-retrieval-based
export CHATNOIR_KEY=...
./run-local.sh RetrievalBasedImpostorGenerator     # -> runs/RetrievalBasedImpostorGenerator/{run,evaluation}
```

The approach is configured with environment variables:

| Variable | Default | What |
|---|---|---|
| `CHATNOIR_KEY` | (required) | ChatNoir API key |
| `IMPOSTOR_INDEX` | `msmarco-document` | [ChatNoir index](https://www.chatnoir.eu/docs/api-general), i.e., the corpus the impostors come from, e.g., `cw22`, `msmarco-document-v2`; several separated by commas |
| `IMPOSTOR_SEARCH_METHOD` | `bm25` | Retrieval model: `bm25` or `default` (ChatNoir's own) |
| `IMPOSTOR_N_QUERIES` | `50` | Queries per text |
| `IMPOSTOR_RESULTS_PER_QUERY` | `25` | Retrieved documents per query |
| `IMPOSTOR_N_POTENTIAL_FACTOR` | `10.0` | Potential impostors: _n_ × factor (Koppel & Winter: 250 / 25) |
| `IMPOSTOR_MIN_WORDS` | `300` | Skip shorter documents |
| `IMPOSTOR_CONCURRENCY` | `4` | Parallel requests |
| `IMPOSTOR_CACHE_DIR` | `~/.cache/pan27-chatnoir` | Directory for ChatNoir's responses |

`impostor-cli list` shows all settings. For example, another index and retrieval model:

```
IMPOSTOR_INDEX=cw22 IMPOSTOR_SEARCH_METHOD=default \
    impostor-cli run RetrievalBasedImpostorGenerator spot-check-dataset runs/retrieval-cw22/run
```

## Requests and the cache

- One text needs 50 searches and up to 1,250 full texts (one request each), so mind the request budget of your API key.
  Try it with fewer first, e.g., `IMPOSTOR_N_QUERIES=5`.
- Rate limits, server errors and dropped connections are retried (`IMPOSTOR_MAX_ATTEMPTS`, `IMPOSTOR_TIMEOUT` in
  seconds). Documents that ChatNoir does not have (HTTP 404) are skipped.
- If a request still fails, the run stops. **Run the same command again to continue**: all responses so far are in the
  cache. A repeated run returns the same impostors without any requests, even if ChatNoir's index has changed; delete the
  cache to retrieve anew. With cached responses, the logged time per text is not the time that the retrieval needed.

## Docker

```
docker build -t pan27-retrieval .
docker run --rm -e CHATNOIR_KEY -v "$PWD/runs:/runs" pan27-retrieval \
    impostor-cli run RetrievalBasedImpostorGenerator /spot-check-dataset /runs/retrieval/run
```

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
- [Nguyen, T., et al. (2016)](https://arxiv.org/abs/1611.09268). MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. CoCo@NIPS.
