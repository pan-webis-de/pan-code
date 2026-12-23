"""LLM paraphrase baseline that prompts a hosted model through an OpenAI-compatible API (OpenAI, Webis, ...).

The prompt is the same as in ``../baseline-llm-huggingface``.
"""
from typing import Any, Dict, Optional

from pan27_impostors import ImpostorGenerationError

from llm_api_client import EndpointImpostorGenerator, SamplingClient

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-5.4-nano-2026-03-17"


class LLMApiImpostorGenerator(EndpointImpostorGenerator):
    """The API is set with environment variables:

    - OPENAI_API_KEY (required)
    - OPENAI_BASE_URL: requests go to <OPENAI_BASE_URL>/chat/completions
    - OPENAI_MODEL: model id, as the API knows it; for OpenAI, use a dated snapshot for comparable runs
    - CACHE_DIR

    :param temperature: OpenAI's reasoning models only accept 1
    :param reasoning_effort: e.g., none or low (default: not sent, i.e., the default of the model)
    :param extra_body: JSON object with further fields of the request, e.g., '{"top_p": 0.95, "max_tokens": 2000}'
    """

    def __init__(self, temperature: float = 1.0, reasoning_effort: Optional[str] = None,
                 extra_body: Optional[Dict[str, Any]] = None, timeout: float = 120, max_attempts: int = 8,
                 concurrency: int = 25, rpm: int = 500, seed: int = 42):
        client = SamplingClient(DEFAULT_BASE_URL, DEFAULT_MODEL, timeout, max_attempts, concurrency, rpm)
        if not client.backend.cfg.api_key:
            raise ImpostorGenerationError(f"No API key for {client.backend.cfg.base_url}: set OPENAI_API_KEY.")
        super().__init__(client, temperature, seed)
        self.reasoning_effort, self.extra_body = reasoning_effort, extra_body or {}

    def request_parameters(self, text: str) -> Dict[str, Any]:
        effort = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        return {**effort, **self.extra_body}

    def describe(self) -> Dict:
        return {**super().describe(), "reasoning_effort": self.reasoning_effort, "extra_body": self.extra_body}
