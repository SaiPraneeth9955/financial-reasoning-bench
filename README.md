# Financial Reasoning Bench

Financial LLM and multi-agent evaluation workbench for questions over financial report tables and prose. The project runs inference, retrieval, calculation and LoRA training on a single laptop. It records all attempts, including incorrect answers and abstentions.

The [follow-up protocol](docs/followup.md) freezes 100 fresh official FinQA questions and expands the LoRA training pool to 600 examples. The [follow-up results](docs/followup-results.md) are reported separately from the published pilot.

On eight frozen FinQA questions, Qwen3 4B scored **0/8 direct**, **0/8 with calculator-free RAG**, and **1/8** in each of four tool-enabled conditions. The Qwen2.5-0.5B LoRA adapter scored **1/8**, compared with **0/8** for its base model on the same program-generation questions. These are small-pilot results. [Full results and denominators](docs/results.md)

## Workbench

![Experiment comparison workbench](artifacts/screenshots/experiments.png)

[Case review screenshot](artifacts/screenshots/case-review.png) · [Adaptation screenshot](artifacts/screenshots/adaptation.png) · [Mobile screenshot](artifacts/screenshots/mobile.png) · [Workbench recording](artifacts/workbench.webm)

- **Case review** opens the source report, links cited passages and rows, and lists model calls, deterministic tool inputs and outputs, and termination.
- **Experiments** compares seven matched conditions and plots observed accuracy against wall-clock latency.
- **Adaptation** shows actual optimizer losses, development checkpoints and base-versus-LoRA outcomes.
- **Dataset** lists split statistics and lets reviewers open failed cases.

## Reproduce

Use Python 3.12, Node 24, and a local Ollama service. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install . pytest ruff httpx
python -m bench.data
npm ci --prefix site
npm --prefix site run build
python -m uvicorn bench.web:app --host 127.0.0.1 --port 8793
```

Open [the local workbench](http://127.0.0.1:8793). The saved experiment views work with the published artifacts. Acquire FinQA before opening source evidence. Start Ollama and pull the three permitted models to enable live inference:

```powershell
ollama pull qwen3:4b
ollama pull qwen2.5-coder:3b
ollama pull nomic-embed-text
python -m bench.evaluate
python -m bench.evaluate --full
```

Evaluation resumes saved cases and verifies source hashes. For a fresh run, use a new checkout and move the published pilot/full result JSON files out of its artifact directory before running the commands. Retain the frozen manifest.

### Local adapter

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for the PyTorch 2.7.1 CUDA 12.8 build used here. Install and download the matching lightweight training stack:

```powershell
python -m pip install transformers==4.53.3 peft==0.16.0
python -m scripts.model
python -m bench.adapt train --steps 24 --budget 240 --preflight-only
python -m bench.adapt train --steps 24 --budget 240
python -m bench.adapt compare
python -m scripts.report
```

The measured run used BF16 and two microbatches per update on an RTX 3050 Laptop GPU with 4 GB VRAM. The preflight exercises the longest tokenized training item and records real forward/backward allocation and timing. The selected adapter is saved locally in `models/adapter`.

## Evidence

| Artifact | Contents |
|---|---|
| [Protocol](docs/research.md) | Related work, hypotheses, experimental controls, metric conventions and limitations |
| [Results](docs/results.md) | Exact denominators, uncertainty, paired changes, ablations and hardware cost |
| [Architecture and safety](docs/architecture.md) | System and agent flows, trust boundaries and controls |
| [Dataset and model cards](docs/cards.md) | Source versions, licenses, dataset restrictions and intended use |
| [Frozen manifest](artifacts/manifest.json) | Split hashes, sample IDs, report overlap and robustness cases |
| [Raw benchmark](artifacts/full.json) | 56 per-condition outcomes and four robustness traces |
| [Preflight](artifacts/preflight.json), [training](artifacts/training.json), [adaptation](artifacts/adaptation.json) | Training configuration, optimization traces and paired inference |
| [Engineering acceptance](docs/acceptance.md) | Automated checks, browser evidence and open limitations |
| [PayPal evidence](docs/portfolio.md) | Role-to-artifact mapping and measured resume bullets |

This project is for financial document research. It provides no investment, lending or eligibility recommendations.
