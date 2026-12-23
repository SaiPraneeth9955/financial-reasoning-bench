"""Acquire the pinned checkpoint used for local LoRA."""

from huggingface_hub import snapshot_download

from bench.data import ROOT

snapshot_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir=ROOT / "models" / "qwen05",
    allow_patterns=["config.json", "generation_config.json", "tokenizer.json",
                    "tokenizer_config.json", "model.safetensors"],
)
