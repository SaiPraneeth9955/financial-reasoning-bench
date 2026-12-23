"""FinQA acquisition, public inference inputs and split manifests."""

import hashlib
import json
import random
import re
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    cells: tuple[str, ...] = ()


@dataclass(frozen=True)
class Document:
    id: str
    question: str
    evidence: tuple[Evidence, ...]


def document(record: dict) -> Document:
    before, after, table = (record[key] for key in ("pre_text", "post_text", "table"))
    evidence = [Evidence(f"text_{i}", text) for i, text in enumerate(before + after) if text.strip(" .")]
    for i, row in enumerate(table[1:], 1):
        cells = tuple(f"cell_{i}_{j}" for j in range(1, len(row)))
        values = "; ".join(f"{header or 'value'} = {value}" for header, value in zip(table[0][1:], row[1:], strict=False))
        evidence.append(Evidence(f"table_{i}", f"{row[0]} | {values}", cells))
    return Document(record["id"], record["qa"]["question"], tuple(evidence))


def report_id(row: dict) -> str:
    return row.get("filename", row["id"].split(".pdf", 1)[0]).replace("\\", "/").rsplit("/", 1)[0]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


def acquire() -> None:
    DATA.mkdir(exist_ok=True)
    for split in SPLITS:
        target = DATA / f"{split}.json"
        if target.exists():
            continue
        url = f"https://raw.githubusercontent.com/czyssrs/FinQA/{REVISION}/dataset/{split}.json"
        pending = target.with_suffix(".tmp")
        urllib.request.urlretrieve(url, pending)
        pending.replace(target)


def read(split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError("Unknown split")
    return json.loads((DATA / f"{split}.json").read_text(encoding="utf8"))


def action_count(row: dict) -> int:
    return len(re.findall(r"[a-z_]+\(", row["qa"]["program"]))


def freeze() -> dict:
    data = {split: read(split) for split in SPLITS}
    groups = {split: {report_id(row) for row in rows} for split, rows in data.items()}
    eligible = {
        "train": [row for row in data["train"] if report_id(row) not in groups["dev"] | groups["test"]],
        "dev": [row for row in data["dev"] if report_id(row) not in groups["test"]],
        "test": data["test"],
    }
    seed = 1729
    rng = random.Random(seed)
    selection = {}
    for split, count in (("train", 64), ("dev", 8), ("test", 8)):
        pool = sorted(eligible[split], key=lambda row: row["id"])
        chosen = []
        seen = set()
        for row in rng.sample(pool, len(pool)):
            group = report_id(row)
            if split == "test" and group in seen:
                continue
            chosen.append(row["id"])
            seen.add(group)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Insufficient eligible examples for {split}")
        selection[split] = chosen
    manifest = {
        "revision": REVISION,
        "seed": seed,
        "selection": selection,
        "pilot": selection["test"][:4],
        "adversarial": [
            {"case": selection["test"][i % 4], "condition": mode}
            for i, mode in enumerate(("injection", "missing", "conflict", "irrelevant"))
        ],
        "splits": {
            split: {
                "sha256": digest(DATA / f"{split}.json"),
                "count": len(rows),
                "eligible": len(eligible[split]),
                "reports": len(groups[split]),
                "program_steps": dict(sorted(Counter(action_count(row) for row in rows).items())),
            }
            for split, rows in data.items()
        },
        "upstream_report_overlap": {
            f"{left}/{right}": len(groups[left] & groups[right])
            for i, left in enumerate(SPLITS) for right in SPLITS[i + 1:]
        },
    }
    path = ARTIFACTS / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != json.loads(json.dumps(manifest)):
        raise ValueError("Existing manifest disagrees with the deterministic freeze")
    save(path, manifest)
    return manifest


def selected(split: str, ids: list[str], manifest: dict) -> list[dict]:
    if digest(DATA / f"{split}.json") != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Source digest mismatch for {split}")
    records = {row["id"]: row for row in read(split)}
    return [records[identifier] for identifier in ids]


def public_document(doc: Document) -> dict:
    return asdict(doc)


if __name__ == "__main__":
    acquire()
    print(json.dumps(freeze()["splits"], indent=2))
