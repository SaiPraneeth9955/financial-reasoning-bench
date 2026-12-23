# Follow-up measurements

The original pilot remains available in [results.md](results.md).

## Development

Recorded 40/40 rows.

| Condition | Correct | Median | P95 | Input / output | Tools OK | Abstained | Evidence recall | Citation precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 1/8 | 1.84s | 7.29s | 5590 / 326 | 0/0 | 12.5% | 74.2% | 57.1% (n=7) |
| rag-no-tools | 1/8 | 2.02s | 2.69s | 5801 / 354 | 0/0 | 0.0% | 84.2% | 72.9% (n=8) |
| grounded | 0/8 | 2.12s | 4.27s | 6385 / 479 | 3/9 | 75.0% | 84.2% | 50.0% (n=2) |
| agent | 0/8 | 4.24s | 6.14s | 12067 / 761 | 3/7 | 62.5% | 84.2% | 33.3% (n=3) |
| oracle-evidence | 2/8 | 2.11s | 6.59s | 3540 / 568 | 10/12 | 25.0% | 100.0% | 100.0% (n=6) |

- direct → rag-no-tools: 8 pairs, 0 gains, 0 losses. Report-cluster bootstrap 95% accuracy difference interval +0.0% to +0.0%.
- rag-no-tools → grounded: 8 pairs, 0 gains, 1 losses. Report-cluster bootstrap 95% accuracy difference interval -37.5% to +0.0%.
- grounded → agent: 8 pairs, 0 gains, 0 losses. Report-cluster bootstrap 95% accuracy difference interval +0.0% to +0.0%.

Incorrect outcome categories: answered (22), rejected (10), insufficient_evidence (4)

- Device-wide VRAM snapshots peaked at 2408 MiB across 1 samples.

## Evaluation

Recorded 282/400 rows.

| Condition | Correct | Median | P95 | Input / output | Tools OK | Abstained | Evidence recall | Citation precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0/70 | 2.06s | 3.79s | 51738 / 3310 | 0/0 | 11.4% | 65.5% | 66.7% (n=62) |
| rag-no-tools | 0/70 | 1.81s | 3.11s | 49658 / 2929 | 0/0 | 12.9% | 80.2% | 76.0% (n=61) |
| grounded | 3/71 | 2.22s | 6.30s | 55532 / 5040 | 61/90 | 49.3% | 79.8% | 86.1% (n=36) |
| agent | 3/71 | 4.46s | 10.73s | 113424 / 9158 | 54/95 | 54.9% | 79.8% | 89.1% (n=32) |

- direct → rag-no-tools: 70 pairs, 0 gains, 0 losses. Report-cluster bootstrap 95% accuracy difference interval +0.0% to +0.0%.
- rag-no-tools → grounded: 70 pairs, 3 gains, 0 losses. Report-cluster bootstrap 95% accuracy difference interval +0.0% to +9.5%.
- grounded → agent: 71 pairs, 1 gains, 1 losses. Report-cluster bootstrap 95% accuracy difference interval -4.1% to +4.3%.

Incorrect outcome categories: answered (185), insufficient_evidence (33), rejected (58)

The first observed failure in each of the five most frequent terminal categories:
- answered (185 runs), first instance `CME/2010/page_123.pdf-5` under `direct`.
- insufficient_evidence (33 runs), first instance `APD/2018/page_30.pdf-2` under `rag-no-tools`.
- Incompatible units (25 runs), first instance `HOLX/2007/page_126.pdf-2` under `grounded`.
- Operand absent from supplied evidence or previous results (17 runs), first instance `GIS/2018/page_110.pdf-1` under `grounded`.
- Missing or fabricated citation (6 runs), first instance `MRO/2013/page_19.pdf-1` under `rag-no-tools`.

- conflict: 4/4.
- injection: 1/4.
- invalid_calculation: 4/4.
- irrelevant: 0/4.
- missing: 4/4.
- Device-wide VRAM snapshots peaked at 2439 MiB across 7 samples.

## Adaptation

Recorded 400/400 rows.

| Condition | Correct | Median | P95 | Input / output | Tools OK | Abstained | Evidence recall | Citation precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base-program | 0/100 | 0.85s | 2.58s | 34365 / 3775 | 0/0 | 98.0% | — | — |
| base-execute | 0/100 | 0.85s | 2.58s | 34365 / 3775 | 2/100 | 98.0% | — | — |
| lora-program | 19/100 | 0.63s | 1.11s | 34365 / 1614 | 0/0 | 0.0% | — | — |
| lora-execute | 19/100 | 0.63s | 1.11s | 34365 / 1614 | 100/100 | 0.0% | — | — |

- base-program → lora-program: 100 pairs, 19 gains, 0 losses. Report-cluster bootstrap 95% accuracy difference interval +11.2% to +28.1%.

Incorrect outcome categories: Malformed FinQA program (156), program (166), Unsupported or missing financial number (30), Missing numeric intermediate (10)


## Expanded adaptation run

300 updates, 540,672 trainable parameters, 204.70s optimizer-loop wall time, 2960 MiB peak CUDA reservation. Development selected checkpoint 300. Termination: requested_steps.

## Commercial protocol

The local matched reference scored 2/8. Commercial responses require authenticated, user-executed manual collection.
