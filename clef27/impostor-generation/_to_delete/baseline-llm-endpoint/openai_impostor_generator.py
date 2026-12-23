"""LLM paraphrase baseline that uses the OpenAI API. The prompt is the one of ``../baseline-llm-paraphrase``."""
import os
from typing import Any, Dict, Optional

from pan27_impostors import ImpostorGenerationError

from baseline_llm_endpoint import CACHE_DIR, EndpointImpostorGenerator, SamplingClient


class OpenAIImpostorGenerator(EndpointImpostorGenerator):
    """:param model: OpenAI model; use a dated snapshot for comparable runs
    :param api_key: default: the environment variable OPENAI_API_KEY
    :param temperature: reasoning models only accept 1
    :param reasoning_effort: e.g., none or low (default: not sent, i.e., the default of the model)
    """

    BASE_URL = "https://api.openai.com/v1"

    def __init__(self, model: str = "gpt-5.4-nano-2026-03-17", api_key: Optional[str] = None, temperature: float = 1.0,
                 reasoning_effort: Optional[str] = None, cache_dir: str = CACHE_DIR, timeout: float = 120,
                 max_attempts: int = 8, concurrency: int = 25, rpm: int = 500, seed: int = 42):
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ImpostorGenerationError("Set OPENAI_API_KEY to your OpenAI API key.")
        super().__init__(SamplingClient(self.BASE_URL, model, api_key, cache_dir, timeout, max_attempts, concurrency, rpm),
                         temperature, seed)
        self.reasoning_effort = reasoning_effort

    def request_parameters(self, text: str) -> Dict[str, Any]:
        return {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

    def describe(self) -> Dict:
        return {**super().describe(), "reasoning_effort": self.reasoning_effort}
