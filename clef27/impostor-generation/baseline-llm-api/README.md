# LLM API Baseline for PAN'27 Impostor Generation

`LLMApiImpostorGenerator` prompts a hosted LLM through an OpenAI-compatible API to paraphrase every text _n_ times, with the
prompt of `../baseline-llm-paraphrase`. The default is OpenAI's `gpt-5.4-nano-2026-03-17`; any other API with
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

`OPENAI_API_KEY` is only used for OpenAI. `IMPOSTOR_REASONING_EFFORT` (e.g., `none`, `low`) sets how much the model reasons;
by default, the model decides. OpenAI's reasoning models only accept the temperature 1, which is the default. Further fields
of the request go into `IMPOSTOR_EXTRA_BODY`, e.g., `'{"top_p": 0.95}'`.

## Failures and the cache

- Timeouts, dropped connections, rate limits and server errors are retried (`IMPOSTOR_MAX_ATTEMPTS`, `IMPOSTOR_TIMEOUT`
  in seconds). Lower `IMPOSTOR_CONCURRENCY` or `IMPOSTOR_RPM` (requests per minute, 0: no limit) if the endpoint is
  overloaded.
- If a request still fails, the run stops. **Run the same command again to continue**: all answers so far are in the cache
  (`IMPOSTOR_CACHE_DIR`, default `~/.cache/pan27-llm-endpoint`).
- Every impostor has its own `seed`, derived from `IMPOSTOR_SEED`, so a rerun returns the same impostors from the cache
  without any requests. The cache does not distinguish endpoints: use another `IMPOSTOR_CACHE_DIR` to compare the same model
  id on two servers.
- `config.json` logs `llm_calls` and `cache_hits`. With cache hits, the logged time per text is not the time that the
  model needed.

`impostor-cli list` shows all settings.
