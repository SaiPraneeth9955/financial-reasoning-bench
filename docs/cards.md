# Dataset and model cards

## FinQA

The official dataset contains financial report prose and tables, questions, reasoning programs and evidence annotations. This repository pins official JSON at commit `0f16e2867befa6840783e58be38c9efb9229d742`. Counts, hashes, report overlap and frozen selections are in the [manifest](../artifacts/manifest.json). Report grouping uses issuer/year. Text, row and cell IDs are stable within the original case.

The upstream repository includes an MIT software license. The Hugging Face dataset card specifies CC BY 4.0 for its dataset copy. Releases exclude the raw datasets. FinQA report excerpts visible in local captures are attributed to Chen et al. [Official source and license](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742) · [Dataset card](https://huggingface.co/datasets/ibm-research/finqa)

## Models

| Component | Installed build | Purpose |
|---|---|---|
| Qwen3 4B | Ollama `qwen3:4b` · `359d7dd4bcda` | Direct, RAG and bounded agents |
| Qwen2.5-Coder 3B | Ollama `qwen2.5-coder:3b` · `f72c60cabf62` | Matched grounded comparison |
| Nomic Embed Text | Ollama `nomic-embed-text` · `0a109f422b47` | Query and passage embeddings |
| Qwen2.5-0.5B-Instruct | Hugging Face · `7ae557604adf67be50417f59c2c2f167def9a775` | Base and LoRA program generation |

The Qwen2.5-0.5B-Instruct model card declares Apache 2.0. The [training log](../artifacts/training.json) records base and adapter hashes, configuration and checkpoint selection. Releases exclude base weights and the local adapter. These models were evaluated on eight numerical financial-report questions. Other formats, languages, time periods and decision-making applications are outside the measured scope. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Ollama Qwen3](https://ollama.com/library/qwen3) · [Ollama Qwen2.5-Coder](https://ollama.com/library/qwen2.5-coder) · [Nomic](https://ollama.com/library/nomic-embed-text)
