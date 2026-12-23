# Research protocol

How do retrieval, deterministic tools, bounded agents, model selection and low-rank adaptation affect financial reasoning quality and cost on a laptop? The experimental unit is a FinQA question. The pilot uses eight question/report groups and counts all rejections and abstentions in the denominator.

## Related work

- FinQA introduced expert-authored questions over financial report prose and tables with reference programs. This project adopts its data and the numerical program-execution task. [Chen et al., 2021](https://arxiv.org/abs/2109.00122)
- ReAct interleaves reasoning and environment actions. This work adapts its action-and-observation pattern to validated programs and one bounded repair. It records concise declared actions and observations. [Yao et al., 2022](https://arxiv.org/abs/2210.03629)
- LoRA freezes pretrained parameters and trains low-rank updates. This project applies rank 8 to query and value projections in a small instruct model and selects by development loss. [Hu et al., 2021](https://arxiv.org/abs/2106.09685)
- FinRobot motivates distinct specialist responsibilities. This work uses planner, evidence/tool executor and deterministic verifier roles. [Yang et al., 2024](https://arxiv.org/abs/2405.14767)
- FinSearchComp evaluates expert-level open-domain financial search and reasoning. This project adopts evidence provenance and adversarial evaluation as goals and scopes retrieval to one known document. [Hu et al., 2025](https://arxiv.org/abs/2509.13160)

These are applied adaptations of specific techniques. The original papers use different systems and experimental conditions.

## Controls

1. Direct versus lexical RAG without tools changes evidence selection under a common 2,500-character evidence budget and 3,072-token model context. Direct uses table-first document order. Evidence IDs add formatting tokens.
2. RAG without tools versus grounded RAG changes the output task and calculator access together. The grounded model declares a typed program using report cell or passage references.
3. Grounded lexical versus grounded hybrid changes ranking. Hybrid fuses BM25-style lexical ranking with Nomic cosine ranking. Semantic-only retrieval is included in retrieval evaluation.
4. Grounded versus agents without verification adds an LLM planner. Agents without verification versus agents with verification adds independent rational arithmetic replay and one repair opportunity. Planner and executor share the same local model.
5. Qwen3 4B and Qwen2.5-Coder 3B run the same grounded config. Their measured behavior includes differences in their quantized builds.
6. Base and LoRA use matched prefixes, lexical evidence and greedy decoding with a 72-token completion ceiling. The program condition scores output through an offline execution oracle. The execute condition exposes the executor and restricts table rows to the retrieved ones. Both conditions reuse the same generation, so they cannot isolate the effect of interactive calculator feedback.

We hypothesized that hybrid ranking could improve evidence coverage, deterministic tools could improve numerical answers, verification could reduce failed programs at additional cost, and LoRA could boost valid program generation. Seed 1729 fixes the selections before inference. The eight-case benchmark extends the frozen four-case pilot. Training uses the first 48 of 64 frozen training samples, with completion-only labels. Checkpoints 1, 12 and 24 are ranked using the same eight development cases.

## Measurement and limitations

Core accuracy uses official execution references and normalizes the official display representation for parseable percentages. Numeric tolerance is the greater of 0.00005 and 1e-6 times the reference magnitude. Adaptation uses raw execution values and program exact match after removing whitespace and case. The restricted evaluator lacks symbolic program equivalence. Gold programs, answers and evidence are unavailable to the inference engines, and training labels come from the train split.

Citation validation checks supplied source IDs. Annotated evidence overlap is an incomplete proxy for support. The unsupported outcome flag indicates either no annotation overlap or a response where abstention was expected. Arithmetic replay checks declared computations and cannot identify all semantic operand or operation errors.

Small samples produce wide descriptive Wilson intervals. Paired results identify discordant outcomes. Timing contains both cold and warm cases and uses grouped model execution to fit the laptop. Ollama device snapshots measure aggregate accelerator use before and after cases. Transient peaks, CPU utilization and wall-plug energy remain unmeasured. PyTorch measures peak allocation and reservation during training and adapted inference.

The four perturbations cover one injection, one unrelated passage, one conflict and one missing case. The perturbation cases with available genuine evidence require the original correct answer. Missing and conflicting evidence require abstention. Pretraining exposure to FinQA is unknown, and report grouping cannot establish whether older and newer filings reuse text. [Measured results](results.md)
