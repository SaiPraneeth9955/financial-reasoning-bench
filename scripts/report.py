"""Audit published run artifacts and generate their result tables."""

import json
import statistics
from collections import Counter

from bench.data import ARTIFACTS, ROOT
from bench.engine import CONDITIONS, MODELS
from bench.evaluate import relations, summarize


def read(name: str) -> dict:
    return json.loads((ARTIFACTS / f"{name}.json").read_text(encoding="utf8"))


def main() -> None:
    manifest, data, pilot, training, adaptation = map(
        read, ("manifest", "full", "pilot", "training", "adaptation"),
    )
    assert data["cases"] == manifest["selection"]["test"]
    assert pilot["cases"] == manifest["pilot"]
    assert all(item in data["results"] for item in pilot["results"])
    for payload in (pilot, data):
        expected = {(case, MODELS[0], condition) for case in payload["cases"] for condition in CONDITIONS}
        expected |= {(case, MODELS[1], "grounded") for case in payload["cases"]}
        actual = {(row["case"], row["model"], row["condition"]) for row in payload["results"]}
        assert actual == expected and len(payload["results"]) == len(expected)
        assert payload["summary"] == summarize(payload["results"])
        assert len(payload["adversarial"]) == payload["planned_adversarial"]
    adapted = adaptation["results"]
    assert {row["case"] for row in adapted} == set(data["cases"])
    assert len({(row["case"], row["condition"]) for row in adapted}) == len(adapted) == 32
    assert adaptation["summary"] == summarize(adapted)
    assert training["selected_step"] == min(training["checkpoints"], key=lambda row: row["dev_loss"])["step"]
    assert training["changed_tensors"] > 0 and len(training["steps"]) == training["config"]["requested_steps"]

    doc = ["# Measured results", "", "Generated from the saved artifacts by `python -m scripts.report`.", "",
           "## Ollama evaluation", "",
           "| Model | Condition | Correct | 95% Wilson interval | Median | P95 | Input / output tokens | Tools OK |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in data["summary"]:
        lo, hi = row["wilson_95"]
        doc.append(f"| {row['model']} | {row['condition']} | {row['correct']}/{row['n']} | "
                   f"{lo:.0%}–{hi:.0%} | {row['median_s']:.2f} s | {row['p95_s']:.2f} s | "
                   f"{row['input_tokens']} / {row['output_tokens']} | {row['successful_tool_calls']}/{row['tool_calls']} |")
    failures = Counter(item["termination"] for item in data["results"] if not item["correct"])
    doc += ["", f"Completed **{len(data['results'])}/{data['planned_core']}** core evaluations. "
            f"Incorrect-case terminations were {', '.join(f'{count} {label}' for label, count in failures.items())}. "
            "Nearest-rank P95 is the worst observation at this sample size.", "",
            "| Condition | Evidence recall | Citation precision when defined | Schema valid | Abstained |",
            "|---|---:|---:|---:|---:|"]
    for row in data["summary"]:
        precision = (f"{row['citation_precision']:.0%} on {row['citation_precision_n']}"
                     if "citation_precision" in row else "—")
        doc.append(f"| {row['model']} / {row['condition']} | {row.get('gold_recall', 0):.0%} | {precision} | "
                   f"{row['schema_valid']:.0%} | {row['abstained']:.0%} |")
    doc += ["", "## Retrieval and robustness", ""]
    for mode in ("lexical", "semantic", "hybrid"):
        entries = [item.get("recall") for item in data["retrieval"] if item["mode"] == mode]
        valid = [value for value in entries if value is not None]
        doc.append(f"- {mode.title()} Recall@8 averaged {statistics.mean(valid):.1%} on {len(valid)}/{len(entries)} measured cases."
                   if valid else f"- {mode.title()} produced no valid retrieval measurement.")
    for row in data["adversarial"]:
        doc.append(f"- {row['perturbation'].title()} {'passed' if row['correct'] else 'failed'} "
                   f"({row['termination'].replace('_', ' ')}).")
    config = training["config"]
    doc += ["", "## Adaptation", "",
            f"Updated {config['trainable']:,} parameters ({config['trainable_percent']:.3f}%) over "
            f"{len(training['steps'])} optimizer steps on {2 * len(training['steps'])} train cases. "
            f"The optimizer loop took {training['training_seconds']:.2f} seconds including development checks. "
            f"Peak CUDA allocation was {training['peak_allocated_mib']:.0f} MiB and reservation was "
            f"{training['peak_reserved_mib']:.0f} MiB. Step {training['selected_step']} had the lowest development loss.",
            "", "| Condition | Execution correct | Exact program | Median generation |",
            "|---|---:|---:|---:|"]
    for row in adaptation["summary"]:
        doc.append(f"| {row['condition']} | {row['correct']}/{row['n']} | "
                   f"{round(row['program_exact'] * row['n'])}/{row['n']} | {row['median_s']:.2f} s |")
    doc += ["", "## Paired comparisons", "",
            "| Left | Right | Matched | Wrong → correct | Correct → wrong |", "|---|---|---:|---:|---:|"]
    for row in relations(data["results"] + adapted):
        left, right = (" / ".join(row[key]) for key in ("left", "right"))
        doc.append(f"| {left} | {right} | {row['n']} | {row['improved']} | {row['regressed']} |")
    seconds = sum(row["latency_s"] for row in data["results"])
    gpu = [row["gpu_after_mib"] for row in data["results"] if row["gpu_after_mib"] is not None]
    gpu_display = f"{max(gpu):,} MiB" if gpu else "unavailable"
    doc += ["", "## Compute", "",
            f"Paid API expenditure was $0.00. Summed end-to-end case time was {seconds:.2f} seconds. "
            f"The maximum post-case device-wide snapshot was {gpu_display}. Transient peak may be higher.",
            f"At a hypothetical 75 W whole-system draw and 0.15 USD/kWh, those case timings imply "
            f"{seconds * .075 / 3600:.4f} kWh and about {seconds * .075 / 3600 * .15:.5f} USD. "
            "This scenario excludes idle gaps, downloads and training. Power and CPU utilization were unmetered.", ""]
    (ROOT / "docs" / "results.md").write_text("\n".join(doc), encoding="utf8")
    print(f"Audited {len(data['results'])} Ollama runs, {len(adapted)} adaptation conditions and {len(training['steps'])} updates.")


if __name__ == "__main__":
    main()
