"""Prospective follow-up cohort, isolated from published artifacts."""
import json
import random
from collections import Counter

from bench.data import ARTIFACTS, DATA, action_count, digest, read, report_id, save

OUT = ARTIFACTS / "followup"


def freeze():
    historical = json.loads((ARTIFACTS / "manifest.json").read_text())
    data = {split: read(split) for split in ("train", "dev", "test")}
    prior = set(historical["selection"]["test"])
    prior_reports = {report_id(row) for row in data["test"] if row["id"] in prior}
    used = {identifier for split in ("train", "dev") for identifier in historical["selection"][split]}
    train_dev = {report_id(row) for split in ("train", "dev") for row in data[split] if row["id"] in used}
    test_reports = {report_id(row) for row in data["test"]}
    dev_reports = {report_id(row) for row in data["dev"]}
    rng = random.Random(49157)
    pool = [row for row in data["test"] if report_id(row) not in train_dev | prior_reports]
    # Sample questions without replacement. Preserve natural difficulty prevalence.
    test = rng.sample(pool, 100)
    train = rng.sample([row for row in data["train"] if report_id(row) not in test_reports | dev_reports], 600)
    dev = rng.sample([row for row in data["dev"] if report_id(row) not in test_reports], 24)
    manifest = {
        "seed": 49157, "sampling": "Uniform questions from report-disjoint eligible pool",
        "eligible_test": len(pool), "test_reports": len({report_id(row) for row in test}),
        "test_steps": dict(Counter(str(action_count(row)) for row in test)),
        "selection": {split: [row["id"] for row in rows]
                      for split, rows in (("train", train), ("dev", dev), ("test", test))},
        "commercial": [row["id"] for row in test[:8]],
        "splits": {split: {"sha256": digest(DATA / f"{split}.json")} for split in data},
    }
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing freeze differs")
    save(path, manifest)


if __name__ == "__main__":
    freeze()
