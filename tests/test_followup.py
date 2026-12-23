import json

from bench.data import ARTIFACTS, DATA, document, report_id, selected
from bench.followup import table_rank
from bench.upgrade import OUT
from scripts.followup_report import paired


def test_fresh_report_groups_do_not_overlap_fit_data():
    manifest = json.loads((OUT / "manifest.json").read_text())
    original = json.loads((ARTIFACTS / "manifest.json").read_text())
    ids = manifest["selection"]
    assert len(ids["test"]) == len(set(ids["test"])) == 100
    assert set(ids["test"]).isdisjoint(original["selection"]["test"])
    assert len(ids["train"]) == 600
    if not (DATA / "test.json").exists():
        return
    reports = {split: {report_id(row) for row in selected(split, keys, manifest)} for split, keys in ids.items()}
    assert reports["test"].isdisjoint(reports["train"] | reports["dev"])
    assert reports["train"].isdisjoint(reports["dev"])
    historical = {report_id(row) for row in selected("test", original["selection"]["test"], original)}
    assert reports["test"].isdisjoint(historical)


def test_table_label_prefers_relevant_row():
    row = {"id": "fixture", "pre_text": ["net operating income was discussed"], "post_text": [],
           "table": [["metric", "2023", "2024"], ["net operating income", "5", "7"],
                     ["cost", "4", "5"]], "qa": {"question": "net operating income growth"}}
    ranked = table_rank(document(row), "lexical", None)
    assert ranked[0].id == "table_1"


def test_cluster_bootstrap_preserves_discordant_pairs():
    left = {"AC/2000/a": False, "AC/2000/b": False, "BD/2001/a": True}
    right = {"AC/2000/a": True, "AC/2000/b": True, "BD/2001/a": False}
    assert paired(left, right) == (3, 2, 1, (-1.0, 1.0))
