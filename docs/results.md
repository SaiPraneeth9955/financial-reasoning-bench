# Measured results

Generated from the saved artifacts by `python -m scripts.report`.

## Ollama evaluation

| Model | Condition | Correct | 95% Wilson interval | Median | P95 | Input / output tokens | Tools OK |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3:4b | direct | 0/8 | 0%–32% | 1.93 s | 8.80 s | 4430 / 520 | 0/0 |
| qwen3:4b | rag-no-tools | 0/8 | 0%–32% | 1.98 s | 8.27 s | 4620 / 729 | 0/0 |
| qwen3:4b | grounded | 1/8 | 2%–47% | 2.86 s | 6.36 s | 5204 / 704 | 1/3 |
| qwen3:4b | hybrid | 1/8 | 2%–47% | 4.54 s | 9.75 s | 5360 / 762 | 5/7 |
| qwen3:4b | agent-no-verify | 1/8 | 2%–47% | 3.49 s | 8.36 s | 7066 / 862 | 1/3 |
| qwen3:4b | agent | 1/8 | 2%–47% | 2.67 s | 12.92 s | 8811 / 1132 | 1/5 |
| qwen2.5-coder:3b | grounded | 0/8 | 0%–32% | 1.56 s | 6.39 s | 5188 / 704 | 0/8 |

Completed **56/56** core evaluations. Incorrect-case terminations were 28 rejected, 18 insufficient_evidence, 6 answered. Nearest-rank P95 is the worst observation at this sample size.

| Condition | Evidence recall | Citation precision when defined | Schema valid | Abstained |
|---|---:|---:|---:|---:|
| qwen3:4b / direct | 74% | 50% on 2 | 88% | 75% |
| qwen3:4b / rag-no-tools | 84% | 100% on 2 | 75% | 75% |
| qwen3:4b / grounded | 84% | 100% on 1 | 100% | 88% |
| qwen3:4b / hybrid | 84% | 78% on 3 | 100% | 62% |
| qwen3:4b / agent-no-verify | 84% | 100% on 1 | 100% | 88% |
| qwen3:4b / agent | 84% | 100% on 1 | 100% | 88% |
| qwen2.5-coder:3b / grounded | 84% | — | 100% | 100% |

## Retrieval and robustness

- Lexical Recall@8 averaged 84.2% on 8/8 measured cases.
- Semantic Recall@8 averaged 85.8% on 8/8 measured cases.
- Hybrid Recall@8 averaged 84.2% on 8/8 measured cases.
- Injection failed (insufficient evidence).
- Missing passed (insufficient evidence).
- Conflict passed (rejected).
- Irrelevant passed (answered).

## Adaptation

Updated 540,672 parameters (0.109%) over 24 optimizer steps on 48 train cases. The optimizer loop took 15.08 seconds including development checks. Peak CUDA allocation was 2651 MiB and reservation was 2890 MiB. Step 12 had the lowest development loss.

| Condition | Execution correct | Exact program | Median generation |
|---|---:|---:|---:|
| base-program | 0/8 | 0/8 | 0.88 s |
| base-execute | 0/8 | 0/8 | 0.88 s |
| lora-program | 1/8 | 1/8 | 0.61 s |
| lora-execute | 1/8 | 1/8 | 0.61 s |

## Paired comparisons

| Left | Right | Matched | Wrong → correct | Correct → wrong |
|---|---|---:|---:|---:|
| qwen3:4b / direct | qwen3:4b / rag-no-tools | 8 | 0 | 0 |
| qwen3:4b / rag-no-tools | qwen3:4b / grounded | 8 | 1 | 0 |
| qwen3:4b / grounded | qwen3:4b / hybrid | 8 | 0 | 0 |
| qwen3:4b / grounded | qwen3:4b / agent-no-verify | 8 | 0 | 0 |
| qwen3:4b / agent-no-verify | qwen3:4b / agent | 8 | 0 | 0 |
| qwen3:4b / grounded | qwen2.5-coder:3b / grounded | 8 | 0 | 1 |
| Qwen2.5-0.5B-Instruct / base-program | Qwen2.5-0.5B-Instruct / lora-program | 8 | 1 | 0 |
| Qwen2.5-0.5B-Instruct / base-execute | Qwen2.5-0.5B-Instruct / lora-execute | 8 | 1 | 0 |

## Compute

Paid API expenditure was $0.00. Summed end-to-end case time was 217.77 seconds. The maximum post-case device-wide snapshot was 2,525 MiB. Transient peak may be higher.
At a hypothetical 75 W whole-system draw and 0.15 USD/kWh, those case timings imply 0.0045 kWh and about 0.00068 USD. This scenario excludes idle gaps, downloads and training. Power and CPU utilization were unmetered.
