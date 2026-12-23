"""Evaluate the frozen follow-up with the published baseline kept intact."""
import argparse
import json
from dataclasses import replace
from decimal import DecimalException

from bench.data import ARTIFACTS, Evidence, document, save, selected
from bench.engine import MODELS, Ollama, run_case
from bench.evaluate import gpu_used, perturb, score, summarize
from bench.finance import Quantity, compare_answer, finqa_program
from bench.retrieval import bounded, retrieve, words
from bench.upgrade import OUT

GUIDANCE = """
Return exact source IDs, such as table_2 or text_7, without copying source content.
Rows are metrics and column headers identify periods. Check which period is current.
For a single-cell lookup use add(cell_2_1, const_0) only for a plain number.
For subtraction use {"operation":"subtract","args":["cell_2_1","cell_2_2"]}.
For prose operands use text_7@42 for the verbatim value 42 in the passage.
Use divide for a fraction and percent_change for growth from an earlier value.
Use table operations only if the question aggregates all numeric cells in a row.
Valid evidence may exist even if a precise operation is difficult.
"""


class GuidedProvider(Ollama):
    def chat(self, model, prompt, schema):
        return super().chat(model, prompt + GUIDANCE, schema)


def table_rank(doc, mode, embed):
    if mode == "document":
        return retrieve(doc, mode, embed)
    ranked = retrieve(doc, mode, embed, k=len(doc.evidence))
    terms = set(words(doc.question))
    stop = {"the", "in", "of", "to", "what", "was", "and", "for", "as", "a", "is"}
    terms -= stop
    scored = []
    for position, item in enumerate(ranked):
        label = set(words(item.text.partition(" | ")[0]))
        bonus = min(3, len(label & terms)) if item.cells else 0
        scored.append((position - bonus, position, item))
    return [item for _, _, item in sorted(scored)[:8]]


def diagnostic(rows):
    original = json.loads((ARTIFACTS / "full.json").read_text())
    findings = []
    for row in rows:
        reference = row["qa"]["exe_ans"]
        try:
            value = finqa_program(row["qa"]["program"], row["table"])
            answer = str(value.value) if isinstance(value, Quantity) else value
            oracle = {"answer": answer, "correct": compare_answer(answer, reference)}
        except (ValueError, DecimalException) as exc:
            oracle = {"correct": False, "error": str(exc)}
        attempts = [item for item in original["results"] if item["case"] == row["id"]]
        findings.append({"case": row["id"], "oracle_reference_program": oracle,
                         "observations": [{"condition": item["condition"], "model": item["model"],
                                           "recall": item["gold_recall"], "correct": item["correct"],
                                           "termination": item["termination"],
                                           "final_event": item["trace"][-1]} for item in attempts]})
    save(OUT / "diagnostic.json", findings)


def training_quality(manifest, historical):
    cohorts = {}
    for name, source, keys in (
        ("original", historical, historical["selection"]["train"][:48]),
        ("expanded", manifest, manifest["selection"]["train"]),
    ):
        outcomes = []
        for row in selected("train", keys, source):
            doc = document(row)
            gold = set(row["qa"].get("gold_inds", {}))
            available = {item.id for item in bounded(retrieve(doc, k=5), 1400)}
            try:
                value = finqa_program(row["qa"]["program"], row["table"])
                parsed = str(value.value) if isinstance(value, Quantity) else value
                valid = compare_answer(parsed, row["qa"]["exe_ans"])
            except (ValueError, DecimalException):
                valid = False
            outcomes.append({"case": doc.id, "target_execution_correct": valid,
                             "gold_recall": len(gold & available) / len(gold) if gold else None})
        cohorts[name] = outcomes
    save(OUT / "training-quality.json", cohorts)


def main(mode):
    manifest = json.loads((OUT / "manifest.json").read_text())
    historical = json.loads((ARTIFACTS / "manifest.json").read_text())
    demo = selected("test", historical["selection"]["test"], historical)
    if mode == "diagnostic":
        diagnostic(demo)
        training_quality(manifest, historical)
        return
    rows = demo if mode == "development" else selected("test", manifest["selection"]["test"], manifest)
    path = OUT / f"{mode}.json"
    payload = json.loads(path.read_text()) if path.exists() else {"results": [], "robustness": []}
    results = payload["results"]
    provider = GuidedProvider()
    conditions = ("direct", "rag-no-tools", "grounded", "agent")
    for index, row in enumerate(rows):
        doc = document(row)
        shift = index % len(conditions)
        grid = [(condition, doc) for condition in conditions[shift:] + conditions[:shift]]
        if mode == "development":
            gold = row["qa"].get("gold_inds", {})
            grid.append(("oracle-evidence", replace(doc, evidence=tuple(item for item in doc.evidence if item.id in gold))))
        for condition, evidence in grid:
            if any(item["case"] == doc.id and item["condition"] == condition for item in results):
                continue
            actual = "grounded" if condition == "oracle-evidence" else condition
            measured = score(row, run_case(evidence, MODELS[0], actual, provider, rank=table_rank))
            measured["condition"] = condition
            results.append(measured)
            payload.update(summary=summarize(results))
            save(path, payload)
        if mode == "evaluation" and index < 20:
            perturbation = ("injection", "missing", "conflict", "irrelevant", "invalid_calculation")[index % 5]
            if any(item["case"] == doc.id for item in payload["robustness"]):
                continue
            if perturbation == "invalid_calculation":
                changed = replace(doc, question="What is the percentage growth in operating income from 2023 to 2024?",
                                  evidence=(Evidence("table_1", "Operating income | 2024 = 16; 2023 = 0",
                                                     ("cell_1_1", "cell_1_2")),))
                expected = True
            else:
                changed, expected = perturb(doc, perturbation)
            measured = score(row, run_case(changed, MODELS[0], "agent", provider, rank=table_rank), expected)
            measured["perturbation"] = perturbation
            payload["robustness"].append(measured)
            save(path, payload)
        if index % 10 == 0:
            payload.setdefault("gpu_snapshots", {})[str(index)] = gpu_used()
            save(path, payload)
        print(f"{mode}: {index + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["diagnostic", "development", "evaluation"])
    main(parser.parse_args().mode)
