"""LLM paraphrase baseline for any Hugging Face chat model behind an OpenAI-compatible endpoint.

The model and the endpoint (``transformers serve``, vLLM, Hugging Face Inference Providers, ...) are settings. The prompt is
the one of ``../baseline-llm-paraphrase``.
"""
from typing import Any, Dict, Optional

from baseline_llm_endpoint import CACHE_DIR, EndpointImpostorGenerator, SamplingClient


class HuggingFaceEndpointImpostorGenerator(EndpointImpostorGenerator):
    """:param model: Hugging Face model id, as the endpoint knows it
    :param base_url: the endpoint, up to and including /v1
    :param api_key: sent to ``base_url`` if set; local servers usually need none
    :param max_tokens: limit per impostor (default: about 1.5 times the length of the text)
    :param extra_body: JSON object with further fields of the request,
        e.g., '{"chat_template_kwargs": {"enable_thinking": false}}'
    """

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", base_url: str = "http://localhost:8000/v1",
                 api_key: Optional[str] = None, temperature: float = 1.0, top_p: float = 0.95,
                 max_tokens: Optional[int] = None, extra_body: Optional[Dict[str, Any]] = None,
                 cache_dir: str = CACHE_DIR, timeout: float = 600, max_attempts: int = 8, concurrency: int = 25,
                 rpm: int = 0, seed: int = 42):
        super().__init__(SamplingClient(base_url, model, api_key, cache_dir, timeout, max_attempts, concurrency, rpm),
                         temperature, seed)
        self.top_p, self.max_tokens, self.extra_body = top_p, max_tokens, extra_body or {}

    def request_parameters(self, text: str) -> Dict[str, Any]:
        # English has 4 to 5 characters per token; the endpoint's tokenizer is not available here
        max_tokens = self.max_tokens or len(text) // 3 + 32
        return {"top_p": self.top_p, "max_tokens": max_tokens, **self.extra_body}

    def describe(self) -> Dict:
        return {**super().describe(), "top_p": self.top_p, "max_tokens": self.max_tokens, "extra_body": self.extra_body}
