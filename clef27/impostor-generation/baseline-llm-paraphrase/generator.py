"""LLM paraphrase impostor baseline.

An instruction-tuned LLM (default: Qwen/Qwen2.5-1.5B-Instruct) paraphrases each text ``n`` times with
sampling. The paraphrases keep the topic and content of the text but are written "by the LLM".

TIRA mounts the model offline, see README.md (``--mount-hf-model``).
"""
import unicodedata
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pan27_impostors import ImpostorGenerator

SYSTEM = "You are a text editor. You only output the rewritten text. No explanations, no extra words. Write in English."
PROMPT = (
    "Rewrite the following text in your own words. Keep its content and length, "
    "but change the wording and sentence structure. Output only the rewritten text.\n\n{text}"
)


def _device() -> str:
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


class LLMParaphraseGenerator(ImpostorGenerator):
    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", batch_size: int = 5,
                 temperature: float = 1.0, top_p: float = 0.95, seed: int = 42):
        super().__init__(seed=seed)
        torch.manual_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if torch.cuda.is_available():  # Linux/Windows with NVIDIA GPU(s)
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
        else:  # Apple Silicon GPU (MPS) if available, otherwise CPU
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto").to(_device())
        self.batch_size, self.temperature, self.top_p = batch_size, temperature, top_p
        self.model_id = model

    def describe(self):
        import transformers

        return {
            "model": self.model_id,
            "model_revision": getattr(self.model.config, "_commit_hash", None),
            "device": str(self.model.device),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "prompt": PROMPT,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        }

    def generate(self, text: str, n: int, text_id: Optional[str] = None) -> List[str]:
        text = unicodedata.normalize("NFKC", text)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(text=text)}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]
        max_new_tokens = int(1.5 * len(self.tokenizer(text)["input_ids"])) + 32
        outputs: List[str] = []
        while len(outputs) < n:
            k = min(self.batch_size, n - len(outputs))
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs, do_sample=True, temperature=self.temperature, top_p=self.top_p,
                    max_new_tokens=max_new_tokens, num_return_sequences=k,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            outputs += self.tokenizer.batch_decode(generated[:, input_len:], skip_special_tokens=True)
        return [o.strip() for o in outputs]
