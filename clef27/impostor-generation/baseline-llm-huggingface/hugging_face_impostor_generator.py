"""LLM paraphrase baseline for any Hugging Face chat model that you run yourself.

The model is served locally with ``transformers serve`` (see serve-and-run.sh) or vLLM. The prompt is the same as
in ``../baseline-llm-api``, the baseline for hosted APIs.
"""
from typing import Any, Dict, Optional

from llm_huggingface_client import EndpointImpostorGenerator, SamplingClient

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # keep in sync with serve-and-run.sh


class HuggingFaceImpostorGenerator(EndpointImpostorGenerator):
    """The model is set with environment variables:

    - OPENAI_MODEL: Hugging Face model id, as the server knows it
    - OPENAI_BASE_URL: the local server; requests go to <OPENAI_BASE_URL>/chat/completions
    - OPENAI_API_KEY: sent to the server if set; local servers usually need none
    - CACHE_DIR

    :param max_tokens: limit per impostor (default: about 1.5 times the length of the text)
    :param extra_body: JSON object with further fields of the request,
        e.g., '{"chat_template_kwargs": {"enable_thinking": false}}'
    """

    def __init__(self, temperature: float = 1.0, top_p: float = 0.95, max_tokens: Optional[int] = None,
                 extra_body: Optional[Dict[str, Any]] = None, timeout: float = 600, max_attempts: int = 8,
                 concurrency: int = 25, rpm: int = 0, seed: int = 42):
        super().__init__(SamplingClient(DEFAULT_BASE_URL, DEFAULT_MODEL, timeout, max_attempts, concurrency, rpm),
                         temperature, seed)
        self.top_p, self.max_tokens, self.extra_body = top_p, max_tokens, extra_body or {}

    def request_parameters(self, text: str) -> Dict[str, Any]:
        # English has 4 to 5 characters per token; the server's tokenizer is not available here
        max_tokens = self.max_tokens or len(text) // 3 + 32
        return {"top_p": self.top_p, "max_tokens": max_tokens, **self.extra_body}

    def describe(self) -> Dict:
        return {**super().describe(), "top_p": self.top_p, "max_tokens": self.max_tokens, "extra_body": self.extra_body}
