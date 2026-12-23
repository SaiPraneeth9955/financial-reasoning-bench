"""Shared no-tools prompts and scoring for commercial manual replay and local Qwen."""
import argparse
import json
from pathlib import Path

from bench.data import document, save, selected
from bench.engine import ANSWER, MODELS, SYSTEM, Ollama, source_lines, validate
from bench.evaluate import accuracy_for
from bench.followup import table_rank
from bench.retrieval import bounded
from bench.upgrade import OUT


def cases():
    manifest = json.loads((OUT / "manifest.json").read_text())
    rows = selected("test", manifest["commercial"], manifest)
    for row in rows:
        doc = document(row)
        evidence = bounded(table_rank(doc, "lexical", None), 2500)
        prompt = (f"Question: {doc.question}\n\n<report>\n{source_lines(evidence)}\n</report>\n"
                  'Return {"answer":"...", "citations":["table_1"], "abstain":false}. '
                  "Return one answer using only supplied evidence. No tools or external lookup.")
        yield row, evidence, prompt


def main(mode, responses):
    if mode == "local" and (OUT / "commercial-local.json").exists():
        return
    if mode == "prepare":
        target = OUT.parent.parent / "private" / "commercial-prompts.md"
        target.parent.mkdir(exist_ok=True)
        text = ["# Manual matched commercial benchmark", "",
                "Use the same displayed model for all eight cases. Open a clean chat for each case. "
                "Disable search/tools when offered and keep default settings. Paste the full block, "
                "time from send to completion, and retain every raw reply including refusals. "
                "Record provider, displayed model, account plan, settings, tool activity, and observed charges. "
                "Provide a JSON array with case, output, latency_s, model, provider, settings, and charge_usd. "
                "Use null for unobservable charges. Output is the original response text or parsed object.", ""]
        for row, _, prompt in cases():
            text += [f"## {row['id']}", "", "```text", SYSTEM, "", prompt, "```", ""]
        target.write_text("\n".join(text), encoding="utf8")
        print(target)
        return
    supplied = {} if responses is None else {item["case"]: item for item in json.loads(responses.read_text())}
    results = []
    for row, evidence, prompt in cases():
        if mode == "local":
            from time import perf_counter

            start = perf_counter()
            try:
                output, counts = Ollama().chat(MODELS[0], prompt, ANSWER)
            except (ValueError, OSError) as exc:
                output, counts = None, {"error": str(exc)}
            item = {"case": row["id"], "model": MODELS[0], "provider": "Ollama",
                    "latency_s": perf_counter() - start, "charge_usd": 0, "output": output, "metrics": counts}
        else:
            if row["id"] not in supplied:
                results.append({"case": row["id"], "status": "missing", "correct": False})
                continue
            item = supplied[row["id"]]
        try:
            output = item["output"]
            output = json.loads(output) if isinstance(output, str) else output
            validate(output, ANSWER)
            valid = bool(output["citations"]) and set(output["citations"]) <= {source.id for source in evidence}
            item["correct"] = bool(valid and not output["abstain"] and accuracy_for(row, output["answer"]))
        except (KeyError, TypeError, ValueError):
            item["correct"] = False
        results.append(item)
    save(OUT / f"commercial-{mode}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "local", "score"])
    parser.add_argument("--responses", type=Path)
    args = parser.parse_args()
    main(args.mode, args.responses)
