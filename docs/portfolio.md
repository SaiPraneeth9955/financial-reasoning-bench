# PayPal role evidence

| Role requirement | Implemented evidence |
|---|---|
| Build LLM and agent workflows | A bounded planner, executor and verifier with citations, typed tool inputs and saved failures. [Engine](../bench/engine.py) |
| Evaluate quality, safety, latency and cost | Matched numerical outcomes, Recall@8, schema and tool metrics, latency distributions, and four frozen robustness cases. [Results](results.md) |
| Run applied research and ablations | Seven Ollama model/strategy conditions and paired ablations with exact denominators. [Protocol](research.md) |
| Fine-tune and select models | BF16 PEFT training on a 4 GB laptop GPU, development-only checkpoint selection and base-versus-adapter results. [Training log](../artifacts/training.json) |
| Work with structured and unstructured data | Pinned FinQA inputs, report-based leakage audit, stable citations, lexical and Nomic retrieval, and read-only SQLite. [Dataset card](cards.md) |
| Explain results to stakeholders | Browser workbench and concise research artifacts with unsuccessful outcomes visible. [README](../README.md) |

## Resume bullets

### Follow-up

- Scaled completion-only Qwen2.5-0.5B LoRA to 600 official FinQA examples and 300 optimizer updates on a 4 GB RTX 3050, selecting the checkpoint on 24 report-disjoint development cases.
- Froze a 100-question, 84-report held-out evaluation and separated reference-program and oracle-evidence diagnostics from ordinary model inputs.
- Diagnosed citation mismatches, invalid table references and abstentions in 56 published pilot runs, then implemented table-aware ranking and schema-constrained evidence-linked calculator calls.

### Published pilot

- Fine-tuned Qwen2.5-0.5B-Instruct using PyTorch, Transformers and PEFT LoRA on a 4 GB RTX 3050, updating 540,672 parameters over 24 optimizer steps with 2,890 MiB peak CUDA reservation.
- Evaluated 56 matched local LLM runs across eight frozen FinQA cases, comparing direct prompting, lexical and hybrid RAG, deterministic tool calls, and bounded agent verification.
- Built a traceable financial reasoning pipeline combining Nomic embeddings, parameterized read-only SQL, Decimal arithmetic, independent rational verification and source-linked abstention.
- Compared the LoRA adapter with its base model on eight matched test questions, preserving the observed 1/8 versus 0/8 execution result and tracking schema, tool and robustness failures.
