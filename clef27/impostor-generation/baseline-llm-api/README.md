# LLM API Baseline for PAN'27 Impostor Generation

`LLMApiImpostorGenerator` prompts a hosted LLM through an OpenAI-compatible API to paraphrase every text _n_ times, with the
same prompt as `../baseline-llm-huggingface`. The default is OpenAI's `gpt-5.4-nano-2026-03-17`; any other API with
`/chat/completions` works too. It needs internet access and therefore cannot run on TIRA. To run a model yourself, see
`../baseline-llm-huggingface`.

Requests go through [minima-llm](https://github.com/trec-auto-judge/minima-llm) (Laura Dietz), which caches answers, limits
the request rate, and retries failed requests with backoff.

## Run it locally

The texts are sent to the provider, and _n_ = 25 requests per text, i.e., 50 per pair, may be billed.

```
pip install -e ../impostors-method -e .
```

**OpenAI**

```
export OPENAI_API_KEY=...
../run-local.sh LLMApiImpostorGenerator
```

**Another API**, e.g., the one of Webis: set its URL, model and key. Requests go to `<IMPOSTOR_BASE_URL>/chat/completions`,
so include `/v1` only if the API has it.

```
export IMPOSTOR_BASE_URL=https://llm.web.webis.de/api
export IMPOSTOR_API_KEY=...
export IMPOSTOR_MODEL=<model id>
../run-local.sh LLMApiImpostorGenerator
```

The variables of minima-llm work as well, e.g., if they are already set for other software. `IMPOSTOR_*` takes precedence:

| Variable | Fallback | Default |
|---|---|---|
| `IMPOSTOR_BASE_URL` | `OPENAI_BASE_URL` | `https://api.openai.com/v1` |
| `IMPOSTOR_MODEL` | `OPENAI_MODEL` | `gpt-5.4-nano-2026-03-17` |
| `IMPOSTOR_API_KEY` | `OPENAI_API_KEY` | none (required) |
| `IMPOSTOR_CACHE_DIR` | `CACHE_DIR` | `~/.cache/pan27-llm-endpoint` |

`OPENAI_API_KEY` is only sent to `OPENAI_BASE_URL` (or to OpenAI if that is not set). If `IMPOSTOR_BASE_URL` is another API,
set `IMPOSTOR_API_KEY`, too.

`IMPOSTOR_REASONING_EFFORT` (e.g., `none`, `low`) sets how much the model reasons;
by default, the model decides. OpenAI's reasoning models only accept the temperature 1, which is the default. Further fields
of the request go into `IMPOSTOR_EXTRA_BODY`, e.g., `'{"top_p": 0.95}'`.

## Docker

```
docker build -t pan27-llm-api .
docker run --rm -e OPENAI_API_KEY -e IMPOSTOR_CACHE_DIR=/runs/cache -v "$PWD/runs:/runs" pan27-llm-api \
    impostor-cli run LLMApiImpostorGenerator /spot-check-dataset /runs/llm-api/run
```

For another API, pass `-e IMPOSTOR_BASE_URL -e IMPOSTOR_MODEL -e IMPOSTOR_API_KEY` instead of `-e OPENAI_API_KEY`. Keep the
cache in the mounted directory, as above: otherwise it is deleted with the container, and a rerun pays for all requests again.
Do not put the key into the `Dockerfile`, because it would stay in the image.

## Failures and the cache

- Timeouts, dropped connections, rate limits and server errors are retried (`IMPOSTOR_MAX_ATTEMPTS`, `IMPOSTOR_TIMEOUT`
  in seconds). Lower `IMPOSTOR_CONCURRENCY` or `IMPOSTOR_RPM` (requests per minute, 0: no limit) if the endpoint is
  overloaded.
- If a request still fails, the run stops. **Run the same command again to continue**: all answers so far are in the cache
  (`IMPOSTOR_CACHE_DIR` or `CACHE_DIR`, default `~/.cache/pan27-llm-endpoint`).
- Every impostor has its own `seed`, derived from `IMPOSTOR_SEED`, so a rerun returns the same impostors from the cache
  without any requests. The cache does not distinguish endpoints: use another `IMPOSTOR_CACHE_DIR` to compare the same model
  id on two servers.
- `config.json` logs `llm_calls` and `cache_hits`. With cache hits, the logged time per text is not the time that the
  model needed.

`impostor-cli list` shows all settings.
