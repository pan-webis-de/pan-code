# LLM Paraphrase Baseline for PAN'27 Impostor Generation

An instruction-tuned LLM (default [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) paraphrases every text _n_ times with sampling
(temperature 1.0, top-p 0.95). The paraphrases keep the content and topic of the text but are written by the
LLM, which makes them in-domain impostors that need no other data.

## Run it locally

Needs a GPU for reasonable speed: an NVIDIA GPU (CUDA) on Linux/Windows or Apple Silicon (MPS) on macOS; otherwise it runs on the CPU.

```
pip install -e ../impostors-method
pip install accelerate torch transformers
../run-local.sh .
```

## Submit to TIRA (TODO)

The model is mounted into the container by [TIRA](https://www.tira.io) (no downloads at runtime, `HF_HUB_OFFLINE=1`):

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --mount-hf-model 'Qwen/Qwen2.5-1.5B-Instruct' \
    --command 'impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0'
```

Pick another model with `--generator-args '{"model": "<hf model id>"}'` (and mount it with `--mount-hf-model`).
