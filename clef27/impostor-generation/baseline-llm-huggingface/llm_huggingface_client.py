"""Paraphrases sampled from an OpenAI-compatible server with minima-llm.

The code of ../baseline-llm-api/llm_api_client.py and ../baseline-llm-huggingface/llm_huggingface_client.py is the same,
because every baseline is built from its own directory. Keep them in sync.

minima-llm (Laura Dietz, https://github.com/trec-auto-judge/minima-llm) caches answers, limits the
request rate and retries with backoff. This module adds what is needed to draw several samples of the same prompt with it:

- Its cache key is the request. Identical requests would all return the same cached answer, so every sample has its
  own ``seed``.
- Read timeouts and dropped connections raise in minima-llm 0.2.8 instead of being retried; ``_Backend`` turns them into
  the status that it retries.
- minima-llm inserts ``/v1`` into URLs that do not end with it. ``_Backend`` always requests
  ``<base_url>/chat/completions``, like the openai package, e.g., for ``https://llm.web.webis.de/api``.
- Empty answers are cached (as the string ``"None"`` if the content is null); they are replaced by a sample with a new seed.
"""
import asyncio
import http.client
import os
import re
import unicodedata
from abc import abstractmethod
from typing import Any, Dict, List, Optional

from minima_llm import MinimaLlmConfig, MinimaLlmFailure, MinimaLlmRequest, OpenAIMinimaLlm

from pan27_impostors import ImpostorGenerationError, ImpostorGenerator

SYSTEM = "You are a text editor. You only output the rewritten text. No explanations, no extra words. Write in English."
PROMPT = (
    "Rewrite the following text in your own words. Keep its content and length, "
    "but change the wording and sentence structure. Output only the rewritten text.\n\n{text}"
)
DEFAULT_CACHE_DIR = "~/.cache/pan27-llm-endpoint"

SEEDS_PER_RUN = 100_000  # distance between the seeds of two runs, so that IMPOSTOR_SEED=42 and 43 share no samples
_THINKING_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


class _Backend(OpenAIMinimaLlm):
    def _endpoint(self, path):
        return self._base + path.removeprefix("/v1")

    async def _post_json(self, url, payload):
        try:
            return await super()._post_json(url, payload)
        except (OSError, http.client.HTTPException) as e:  # includes TimeoutError and ConnectionError
            return 408, {}, f"URLError: {type(e).__name__}: {e}".encode()


def _answer(raw: Dict[str, Any]) -> str:
    """The text of a response, without the reasoning that some models put in front of it; "" if there is none."""
    text = raw["choices"][0]["message"]["content"] or ""
    if "<think>" not in text and "</think>" in text:  # the chat template already opened the block
        text = text.split("</think>", 1)[1]
    return _THINKING_RE.sub("", text).strip()


def _env(variable: str, default: Optional[str] = None) -> Optional[str]:
    return os.environ.get(variable) or default  # like minima-llm, an empty variable is not set


class SamplingClient:
    """The model is set with the environment variables of minima-llm: OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY and
    CACHE_DIR."""

    def __init__(self, default_base_url: str, default_model: str, timeout: float, max_attempts: int, concurrency: int,
                 rpm: int):
        self.backend = _Backend(MinimaLlmConfig(
            base_url=_env("OPENAI_BASE_URL", default_base_url), model=_env("OPENAI_MODEL", default_model),
            api_key=_env("OPENAI_API_KEY"), cache_dir=os.path.expanduser(_env("CACHE_DIR", DEFAULT_CACHE_DIR)),
            timeout_s=timeout, max_attempts=max_attempts, max_outstanding=concurrency, rpm=rpm))

    def sample(self, messages: List[Dict[str, str]], n: int, seed: int, temperature: float,
               parameters: Dict[str, Any], resample_rounds: int = 3) -> List[str]:
        """``n`` non-empty answers to ``messages``.

        :param parameters: further fields of the request, e.g., ``top_p``
        :param resample_rounds: how often empty answers are replaced by new samples
        :raises ImpostorGenerationError: if requests fail for good. Answers received so far stay in the cache.
        """
        return asyncio.run(self._sample(messages, n, seed, temperature, parameters, resample_rounds))

    async def _sample(self, messages, n, seed, temperature, parameters, resample_rounds):
        answers: List[str] = []
        next_seed = seed * SEEDS_PER_RUN
        for _ in range(1 + resample_rounds):
            missing = n - len(answers)
            requests = [MinimaLlmRequest(request_id=f"seed {s}", messages=messages, temperature=temperature,
                                         extra={**parameters, "seed": s})
                        for s in range(next_seed, next_seed + missing)]
            next_seed += missing
            results = await asyncio.gather(*(self.backend.generate(r) for r in requests))
            failures = [r for r in results if isinstance(r, MinimaLlmFailure)]
            if failures:
                f = failures[0]
                raise ImpostorGenerationError(
                    f"{len(failures)} of {missing} requests to {self.backend.cfg.base_url} failed after up to "
                    f"{f.attempts} attempts, e.g., {f.error_type}: {f.message} {f.body_snippet or ''}\n"
                    f"All answers received so far are cached: run the same command again to continue.")
            answers += [a for a in (_answer(r.raw) for r in results) if a]
            if len(answers) == n:
                if n > 1 and len(set(answers)) == 1:
                    raise ImpostorGenerationError(
                        f"All {n} answers are identical: the endpoint does not sample. With transformers serve, set "
                        f"IMPOSTOR_EXTRA_BODY (see README.md); otherwise check the temperature.")
                return answers
        raise ImpostorGenerationError(
            f"{self.backend.cfg.model} gave only {len(answers)} of {n} non-empty answers. If it is a reasoning model, turn "
            f"reasoning off or raise the token limit.")

    def statistics(self) -> Dict[str, int]:
        pulse = self.backend.get_pulse()
        return {"llm_calls": pulse.llm_calls, "cache_hits": pulse.cache_hits,
                "input_tokens": pulse.input_tokens, "output_tokens": pulse.output_tokens}


class EndpointImpostorGenerator(ImpostorGenerator):
    """Every impostor is one sampled paraphrase of the text."""

    def __init__(self, client: SamplingClient, temperature: float, seed: int):
        super().__init__(seed=seed)
        self.client, self.temperature = client, temperature

    @abstractmethod
    def request_parameters(self, text: str) -> Dict[str, Any]:
        """Fields of the request besides model, messages, temperature and seed."""

    def generate(self, text: str, n: int) -> List[str]:
        text = unicodedata.normalize("NFKC", text)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(text=text)}]
        return self.client.sample(messages, n, self.seed, self.temperature, self.request_parameters(text))

    def describe(self) -> Dict:
        config = self.client.backend.cfg
        # with cache hits, the logged time per text is not the time the model needed
        return {"model": config.model, "base_url": config.base_url, "temperature": self.temperature, "prompt": PROMPT,
                "system": SYSTEM, **self.client.statistics()}
