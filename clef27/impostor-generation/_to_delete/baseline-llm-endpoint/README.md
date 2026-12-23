# LLM Endpoint Baselines for PAN'27 Impostor Generation

Two baselines that paraphrase every text _n_ times, like `../baseline-llm-paraphrase` (same prompt), but request the
paraphrases from an OpenAI-compatible endpoint instead of loading a model themselves:

| Approach | Model | Runs on TIRA |
|---|---|---|
| `HuggingFaceEndpointImpostorGenerator` | any Hugging Face chat model, default [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | yes, the model is served inside the container |
| `OpenAIImpostorGenerator` | OpenAI API, default `gpt-5.4-nano-2026-03-17` | no, needs internet access |

Requests go through [minima-llm](https://github.com/trec-auto-judge/minima-llm) (Laura Dietz), which caches answers, limits
the request rate, and retries failed requests with backoff.

```
pip install -e ../impostors-method -e .
```

## Hugging Face models

Start a server in one terminal, e.g., `transformers serve` (NVIDIA GPU, Apple Silicon or CPU):

```
pip install "transformers[serving]" accelerate torch
transformers serve Qwen/Qwen2.5-1.5B-Instruct
```

and run the baseline in another:

```
export IMPOSTOR_EXTRA_BODY='{"generation_config": "{\"do_sample\": true}"}'   # only for transformers serve
../run-local.sh HuggingFaceEndpointImpostorGenerator
```

`transformers serve` ignores the temperature if the model's `generation_config.json` does not enable sampling, and then
returns _n_ identical texts; the setting above enables it. The baseline stops with an error if all answers are identical.

**Another model**: serve it and set `IMPOSTOR_MODEL=<hf model id>`.
**Another endpoint**: set `IMPOSTOR_BASE_URL` (including `/v1`) and, if needed, `IMPOSTOR_API_KEY`, e.g., for vLLM
(`vllm serve <hf model id>`) or Hugging Face Inference Providers (`https://router.huggingface.co/v1`).
**Reasoning models**: `<think>` blocks are removed, but count towards the token limit. Turn reasoning off, e.g., for Qwen3
with `"chat_template_kwargs": {"enable_thinking": false}` in `IMPOSTOR_EXTRA_BODY`, or raise `IMPOSTOR_MAX_TOKENS`.

## OpenAI

The texts are sent to OpenAI and the requests are billed: _n_ = 25 requests per text, i.e., 50 per pair.

```
export OPENAI_API_KEY=...
../run-local.sh OpenAIImpostorGenerator
```

`IMPOSTOR_MODEL` selects the model and `IMPOSTOR_REASONING_EFFORT` (e.g., `none`, `low`) how much it reasons; by default,
the model decides. Reasoning models only accept the temperature 1, which is the default.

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

`impostor-cli list` shows all settings. Tests: `pip install -e ".[test]" && pytest`.

## Submit to TIRA (TODO)

`serve-and-run.sh` serves the mounted model inside the container and runs `HuggingFaceEndpointImpostorGenerator` on it:

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --mount-hf-model 'Qwen/Qwen2.5-1.5B-Instruct' \
    --command 'serve-and-run.sh $inputDataset $outputDir'
```

For another model, change `--mount-hf-model` and put `IMPOSTOR_MODEL=<hf model id>` in front of the command.
