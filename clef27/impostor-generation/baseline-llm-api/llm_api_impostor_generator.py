"""LLM paraphrase baseline that prompts a hosted model through an OpenAI-compatible API (OpenAI, Webis, ...).

The prompt is the same as in ``../baseline-llm-huggingface``.
"""
import os
from typing import Any, Dict, Optional

from pan27_impostors import ImpostorGenerationError

from llm_api_client import CACHE_DIR, EndpointImpostorGenerator, SamplingClient

OPENAI_URL = "https://api.openai.com/v1"
# The names that minima-llm uses are fallbacks for IMPOSTOR_BASE_URL and IMPOSTOR_MODEL (IMPOSTOR_CACHE_DIR: see CACHE_DIR)
BASE_URL = os.environ.get("OPENAI_BASE_URL") or OPENAI_URL
MODEL = os.environ.get("OPENAI_MODEL") or "gpt-5.4-nano-2026-03-17"


class LLMApiImpostorGenerator(EndpointImpostorGenerator):
    """:param model: model id, as the API knows it; for OpenAI, use a dated snapshot for comparable runs
    :param base_url: the API; requests go to <base_url>/chat/completions
    :param api_key: default: the environment variable OPENAI_API_KEY, but only for the API it belongs to, i.e.,
        OPENAI_BASE_URL (or OpenAI if that is not set). It is never sent to another base_url.
    :param temperature: OpenAI's reasoning models only accept 1
    :param reasoning_effort: e.g., none or low (default: not sent, i.e., the default of the model)
    :param extra_body: JSON object with further fields of the request, e.g., '{"top_p": 0.95, "max_tokens": 2000}'
    """

    def __init__(self, model: str = MODEL, base_url: str = BASE_URL, api_key: Optional[str] = None,
                 temperature: float = 1.0, reasoning_effort: Optional[str] = None,
                 extra_body: Optional[Dict[str, Any]] = None, cache_dir: str = CACHE_DIR, timeout: float = 120,
                 max_attempts: int = 8, concurrency: int = 25, rpm: int = 500, seed: int = 42):
        if not api_key and base_url.rstrip("/") == BASE_URL.rstrip("/"):
            api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ImpostorGenerationError(
                f"No API key for {base_url}: set IMPOSTOR_API_KEY (or OPENAI_API_KEY for {BASE_URL}).")
        super().__init__(SamplingClient(base_url, model, api_key, cache_dir, timeout, max_attempts, concurrency, rpm),
                         temperature, seed)
        self.reasoning_effort, self.extra_body = reasoning_effort, extra_body or {}

    def request_parameters(self, text: str) -> Dict[str, Any]:
        effort = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        return {**effort, **self.extra_body}

    def describe(self) -> Dict:
        return {**super().describe(), "reasoning_effort": self.reasoning_effort, "extra_body": self.extra_body}
