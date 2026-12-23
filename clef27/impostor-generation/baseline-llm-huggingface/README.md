# Hugging Face LLM Baseline for PAN'27 Impostor Generation

`HuggingFaceImpostorGenerator` paraphrases every text _n_ times with a Hugging Face chat model that runs on your own machine
(default [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)), with the same prompt
as `../baseline-llm-api`. The model runs in a local server (`transformers serve`, vLLM), so models can be exchanged without changing
code. No text leaves your machine and no API key is needed. For hosted models, see `../baseline-llm-api`.

Requests go through [minima-llm](https://github.com/trec-auto-judge/minima-llm) (Laura Dietz), which caches answers, limits
the request rate, and retries failed requests with backoff.

## Run it locally

NVIDIA GPU, Apple Silicon or CPU:

```
pip install -e ../impostors-method -e . "transformers[serving]" accelerate torch
./serve-and-run.sh ../spot-check-dataset ../runs/HuggingFaceImpostorGenerator/run
impostor-cli evaluate ../spot-check-dataset ../runs/HuggingFaceImpostorGenerator/evaluation \
    --impostors ../runs/HuggingFaceImpostorGenerator/run --jobs 0
```

`serve-and-run.sh` starts the server, generates the impostors, and stops the server.

To keep the server running between runs, start it in one terminal with `transformers serve Qwen/Qwen2.5-1.5B-Instruct` and
use another for:

```
export IMPOSTOR_EXTRA_BODY='{"generation_config": "{\"do_sample\": true}"}'   # only for transformers serve
../run-local.sh HuggingFaceImpostorGenerator
```

`transformers serve` ignores the temperature if the model's `generation_config.json` does not enable sampling, and then
returns _n_ identical texts; the setting above enables it (`serve-and-run.sh` sets it for you). The baseline stops with an
error if all answers are identical.

**Another model**: set `OPENAI_MODEL=<hf model id>` (and serve that model).
**Another server**: set `OPENAI_BASE_URL`, e.g., for vLLM (`vllm serve <hf model id>`) on another port. Requests go to
`<OPENAI_BASE_URL>/chat/completions`. If `OPENAI_BASE_URL` is still set to a hosted API, the texts are sent there: `unset` it
before you use `../run-local.sh` (`serve-and-run.sh` always uses its own local server).
**Reasoning models**: `<think>` blocks are removed, but count towards the token limit. Turn reasoning off, e.g., for Qwen3
with `"chat_template_kwargs": {"enable_thinking": false}` in `IMPOSTOR_EXTRA_BODY`, or raise `IMPOSTOR_MAX_TOKENS`.

## Failures and the cache

- Timeouts, dropped connections, rate limits and server errors are retried (`IMPOSTOR_MAX_ATTEMPTS`, `IMPOSTOR_TIMEOUT`
  in seconds). Lower `IMPOSTOR_CONCURRENCY` or `IMPOSTOR_RPM` (requests per minute, 0: no limit) if the endpoint is
  overloaded.
- If a request still fails, the run stops. **Run the same command again to continue**: all answers so far are in the cache
  (`CACHE_DIR`, default `~/.cache/pan27-llm-endpoint`).
- Every impostor has its own `seed`, derived from `IMPOSTOR_SEED`, so a rerun returns the same impostors from the cache
  without any requests. The cache does not distinguish endpoints: use another `CACHE_DIR` to compare the same model
  id on two servers.
- `config.json` logs `llm_calls` and `cache_hits`. With cache hits, the logged time per text is not the time that the
  model needed.

`impostor-cli list` shows all other settings (`IMPOSTOR_*`).

## Submit to TIRA (TODO)

`serve-and-run.sh` serves the mounted model inside the container and runs `HuggingFaceImpostorGenerator` on it:

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --mount-hf-model 'Qwen/Qwen2.5-1.5B-Instruct' \
    --command 'serve-and-run.sh $inputDataset $outputDir'
```

For another model, change `--mount-hf-model` and put `OPENAI_MODEL=<hf model id>` in front of the command.
