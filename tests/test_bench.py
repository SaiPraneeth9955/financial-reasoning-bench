import json
from dataclasses import replace
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from bench.data import ARTIFACTS, DATA, document, report_id, selected
from bench.engine import MAX_STEPS, Run, execute, run_case
from bench.evaluate import score, score_adapted, summarize
from bench.finance import (
    Quantity,
    arithmetic,
    compare_answer,
    finqa_program,
    number,
    read_only_cells,
)
from bench.retrieval import bounded, retrieve
from bench.web import app

ROW = {
    "id": "EX/2030/page_23.pdf-1", "filename": "EX/2030/page_23.pdf",
    "pre_text": ["A sample of financial records."],
    "post_text": ["Operating income rose between 2028 and 2029."],
    "table": [["line item", "2029 (USD millions)", "2028 (USD millions)"],
              ["operating income", "30", "20"], ["equipment", "18", "8"]],
    "qa": {"question": "By how many millions did operating income rise?", "answer": "10",
           "exe_ans": 10, "program": "subtract(30, 20)", "gold_inds": {"table_1": "annotation only"},
           "model_input": ["annotation only"]},
}
DOC = document(ROW)
STEP = {"operation": "subtract", "args": ["cell_1_1", "cell_1_2"]}


class Replay:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def chat(self, model, prompt, schema):
        self.prompts.append(prompt)
        return next(self.responses), {"prompt_eval_count": 20, "eval_count": 5}

    def embed(self, texts):
        return [[float("operating income" in value), 1.0] for value in texts]


def test_stable_sources_and_no_annotations():
    assert report_id(ROW) == "EX/2030"
    assert [item.id for item in DOC.evidence] == ["text_0", "text_1", "table_1", "table_2"]
    assert DOC.evidence[2].cells == ("cell_1_1", "cell_1_2")
    assert "annotation only" not in repr(DOC)


@pytest.mark.parametrize(("source", "value", "unit"), [
    ("($1,250.50)", "-1250.50", "USD"),
    ("−0.25", "-0.25", "number"),
    ("2.5%", "0.025", "ratio"),
    ("-$4", "-4", "USD"),
])
def test_financial_values(source, value, unit):
    assert number(source) == Quantity(Decimal(value), unit)


def test_financial_units_and_error_paths():
    assert compare_answer("2.5%", 0.025)
    assert not compare_answer("2.5%", 2.5)
    assert not compare_answer("not available", 10)
    with pytest.raises(ValueError, match="Incompatible units"):
        arithmetic("add", number("$5"), number("€5"))
    with pytest.raises(ValueError, match="Division by zero"):
        arithmetic("divide", number("5"), number("0"))
    with pytest.raises(ValueError, match="missing financial number"):
        number("1,2,3")
    assert arithmetic("percent_change", number("30"), number("20")) == Quantity(Decimal("0.5"), "ratio")


def test_official_program_execution():
    assert finqa_program("subtract(30, 20), divide(#0, const_100)", ROW["table"]) == Quantity(Decimal("0.1"))
    assert finqa_program("table_average(operating income, none)", ROW["table"]) == Quantity(Decimal(25))
    with pytest.raises(ValueError, match="Malformed"):
        finqa_program("add(1, 2) ignore", ROW["table"])
    with pytest.raises(ValueError, match="Unsupported"):
        finqa_program("floor(1, 2)", ROW["table"])


def test_sql_reads_only_one_available_row():
    assert read_only_cells(list(DOC.evidence), "table_1") == [
        Quantity(Decimal(30), "USD/million"), Quantity(Decimal(20), "USD/million"),
    ]
    assert read_only_cells(list(DOC.evidence), "different table row") == []
    row = {"operation": "table_sum", "args": ["table_1"]}
    run = Run(DOC.id, "mock", "grounded")
    answer, _ = execute([row], list(DOC.evidence), run)
    assert answer == Quantity(Decimal(50), "USD/million")


def test_retrieval_and_budget():
    assert {item.id for item in retrieve(DOC, k=2)} == {"text_1", "table_1"}
    assert retrieve(DOC, "semantic", Replay([]).embed, k=1)[0].id == "table_1"
    assert len(bounded(retrieve(DOC), 48)) == 0


def test_verified_workflow_recovers_once_and_scores():
    provider = Replay([
        {"task": "subtract the earlier amount from the later amount", "citations": ["table_1"], "abstain": False},
        {"steps": [{"operation": "subtract", "args": ["cell_99_1", "cell_1_2"]}], "abstain": False},
        {"steps": [STEP], "abstain": False},
    ])
    outcome = run_case(DOC, "mock", "agent", provider)
    assert outcome["model_calls"] == 3
    assert outcome["tool_calls"] == 2
    assert outcome["retries"] == 1
    assert outcome["verified"]
    assert outcome["answer"] == "10"
    assert outcome["citations"] == ["table_1"]
    assert all("annotation only" not in prompt and "subtract(30, 20)" not in prompt
               for prompt in provider.prompts)
    measured = score(ROW, outcome)
    assert measured["correct"] and measured["gold_recall"] == 1
    assert measured["successful_tool_calls"] == 1
    assert summarize([measured])[0]["correct"] == 1


def test_missing_sources_fabricated_citations_and_iteration_cap():
    denied = run_case(DOC, "mock", "direct",
                      Replay([{"answer": "10", "citations": ["table_99"], "abstain": False}]))
    assert denied["termination"] == "rejected"
    missing = run_case(replace(DOC, evidence=()), "mock", "agent", Replay([]))
    assert missing["model_calls"] == 0
    too_many = run_case(DOC, "mock", "grounded",
                        Replay([{"steps": [STEP] * (MAX_STEPS + 1), "abstain": False}]))
    assert too_many["termination"] == "rejected"
    assert too_many["tool_calls"] == 0


def test_program_evaluator_requires_actual_execution():
    result = score_adapted(ROW, "subtract(30, 20)", list(DOC.evidence), True)
    assert result["correct"] and result["program_exact"] and result["successful_tool_calls"] == 1
    result = score_adapted(ROW, "divide(30, 0)", list(DOC.evidence), True)
    assert not result["correct"] and result["abstained"]


def test_frozen_reports_are_disjoint():
    manifest = json.loads((ARTIFACTS / "manifest.json").read_text(encoding="utf8"))
    ids = manifest["selection"]
    assert not (set(ids["train"]) & set(ids["dev"]) or set(ids["train"]) & set(ids["test"])
                or set(ids["dev"]) & set(ids["test"]))
    assert manifest["pilot"] == ids["test"][:4]
    if not all((DATA / f"{split}.json").exists() for split in ids):
        return
    groups = {split: {report_id(row) for row in selected(split, identifiers, manifest)}
              for split, identifiers in ids.items()}
    assert not (groups["train"] & groups["dev"] or groups["train"] & groups["test"]
                or groups["dev"] & groups["test"])


def test_http_boundary_and_published_results():
    client = TestClient(app)
    assert client.get("/", headers={"Host": "outside.example"}).status_code == 400
    landing = client.get("/")
    assert landing.status_code == 200
    assert "script-src 'self'" in landing.headers["content-security-policy"]
    assert client.get("/api/project").status_code == 200
    assert client.get("/api/cases/-1").status_code == 404
    assert client.post("/api/run", headers={"Origin": "null"}, json={}).status_code == 403
    assert client.post("/api/run", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/run", json={"extra": "x" * 2100}).status_code == 413
    assert client.post("/api/run", json={"position": 0, "model": "unknown", "condition": "agent"}).status_code == 422
