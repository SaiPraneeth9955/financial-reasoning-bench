"""Reconcile follow-up JSON and compute report-cluster paired intervals."""
import json
import random
from collections import Counter, defaultdict

from bench.data import ROOT
from bench.evaluate import summarize
from bench.upgrade import OUT


def get(name):
    if name == "evaluation" and (OUT / "evaluation-release.json").exists():
        name = "evaluation-release"
    path = OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def paired(left, right):
    groups = defaultdict(list)
    ids = sorted(left.keys() & right.keys())
    for identifier in ids:
        report = identifier.rsplit("/", 1)[0]
        groups[report].append(int(right[identifier]) - int(left[identifier]))
    rng = random.Random(49157)
    clusters = list(groups.values())
    samples = []
    if clusters:
        for _ in range(2000):
            draw = [value for group in rng.choices(clusters, k=len(clusters)) for value in group]
            samples.append(sum(draw) / len(draw))
    samples.sort()
    return len(ids), sum(not left[i] and right[i] for i in ids), sum(left[i] and not right[i] for i in ids), (
        (samples[50], samples[1949]) if samples else None
    )


def main():
    manifest = get("manifest")
    holdout = set(manifest["selection"]["test"])
    lines = ["# Follow-up measurements", "", "The original pilot remains available in [results.md](results.md).", ""]
    for name, total in (("development", 40), ("evaluation", 400), ("adaptation", 400),
                        ("pilot-adapter", 200)):
        payload = get(name)
        rows = payload.get("results", [])
        if not rows:
            continue
        ids = {(row["case"], row["condition"], row["model"]) for row in rows}
        assert len(ids) == len(rows)
        if name != "development":
            assert all(row["case"] in holdout for row in rows)
        metrics = summarize(rows)
        assert metrics == payload["summary"]
        lines += [f"## {name.title()}", "", f"Recorded {len(rows)}/{total} rows.", "",
                  "| Condition | Correct | Median | P95 | Input / output | Tools OK | Abstained | Evidence recall | Citation precision |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for item in metrics:
            recall = item.get("gold_recall")
            recall = "—" if recall is None else f"{recall:.1%}"
            precision = item.get("citation_precision")
            precision = "—" if precision is None else f"{precision:.1%} (n={item['citation_precision_n']})"
            lines.append(f"| {item['condition']} | {item['correct']}/{item['n']} | {item['median_s']:.2f}s | "
                         f"{item['p95_s']:.2f}s | {item['input_tokens']} / {item['output_tokens']} | "
                         f"{item['successful_tool_calls']}/{item['tool_calls']} | {item.get('abstained', 0):.1%} | "
                         f"{recall} | {precision} |")
        groups = defaultdict(dict)
        for row in rows:
            groups[row["condition"]][row["case"]] = row["correct"]
        lines += [""]
        for a, b in (("direct", "rag-no-tools"), ("rag-no-tools", "grounded"),
                     ("grounded", "agent"), ("base-program", "lora-program")):
            if a in groups and b in groups:
                n, gain, fall, interval = paired(groups[a], groups[b])
                if interval:
                    lines.append(f"- {a} → {b}: {n} pairs, {gain} gains, {fall} losses. "
                                 f"Report-cluster bootstrap 95% accuracy difference interval {interval[0]:+.1%} to {interval[1]:+.1%}.")
        counts = Counter(item.get("termination", item.get("error") or "program") for item in rows if not item["correct"])
        lines.extend(["", "Incorrect outcome categories: " + ", ".join(f"{key} ({value})" for key, value in counts.items()), ""])
        if name == "evaluation":
            first = {}
            for row in rows:
                if row["correct"]:
                    continue
                event = row["trace"][-1] if row["trace"] else {}
                category = event.get("error", row["termination"])
                first.setdefault(category, row)
            lines += ["The first observed failure in each of the five most frequent terminal categories:"]
            terminal = Counter((row["trace"][-1].get("error", row["termination"]) if row["trace"] else row["termination"])
                               for row in rows if not row["correct"])
            for category, count in terminal.most_common(5):
                example = first[category]
                lines.append(f"- {category} ({count} runs), first instance `{example['case']}` "
                             f"under `{example['condition']}`.")
            lines += [""]
        for key in ("robustness", "gpu_snapshots"):
            if key == "robustness" and payload.get(key):
                robustness = payload[key]
                for kind in sorted({row["perturbation"] for row in robustness}):
                    cases = [row for row in robustness if row["perturbation"] == kind]
                    lines.append(f"- {kind}: {sum(row['correct'] for row in cases)}/{len(cases)}.")
            if key == "gpu_snapshots" and payload.get(key):
                samples = [value for value in payload[key].values() if value is not None]
                if samples:
                    lines.append(f"- Device-wide VRAM snapshots peaked at {max(samples)} MiB across {len(samples)} samples.")
        lines += [""]
    training = get("training")
    original_adapter = get("pilot-adapter").get("results", [])
    expanded_adapter = get("adaptation").get("results", [])
    if original_adapter and expanded_adapter:
        left = {row["case"]: row["correct"] for row in original_adapter if row["condition"] == "pilot-lora-program"}
        right = {row["case"]: row["correct"] for row in expanded_adapter if row["condition"] == "lora-program"}
        n, gain, fall, interval = paired(left, right)
        if interval:
            lines += ["## Original versus expanded LoRA", "",
                      f"{n} matched questions, {gain} gains and {fall} losses for expanded training. "
                      f"Report-cluster bootstrap interval {interval[0]:+.1%} to {interval[1]:+.1%}.", ""]
    if training.get("steps"):
        lines += ["## Expanded adaptation run", "",
                  f"{len(training['steps'])} updates, {training['config']['trainable']:,} trainable parameters, "
                  f"{training['training_seconds']:.2f}s optimizer-loop wall time, "
                  f"{training['peak_reserved_mib']:.0f} MiB peak CUDA reservation. "
                  f"Development selected checkpoint {training.get('selected_step')}. "
                  f"Termination: {training.get('stop', 'in progress')}.", ""]
    commercial = get("commercial-local")
    if commercial:
        lines += ["## Commercial protocol", "",
                  f"The local matched reference scored {sum(row['correct'] for row in commercial)}/{len(commercial)}. "
                  "Commercial responses require authenticated, user-executed manual collection.", ""]
    (ROOT / "docs" / "followup-results.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
