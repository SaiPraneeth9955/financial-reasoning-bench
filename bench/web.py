"""Loopback FastAPI service for published results and bounded local experiments."""

import json
from functools import lru_cache
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from bench.data import (
    ARTIFACTS,
    DATA,
    ROOT,
    action_count,
    document,
    public_document,
    save,
    selected,
)
from bench.engine import CONDITIONS, MODELS, run_case

app = FastAPI(title="Financial Reasoning Bench", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
site = ROOT / "site"
asset_dir = site / "dist" if (site / "dist" / "app.js").exists() else site
app.mount("/assets", StaticFiles(directory=asset_dir), name="assets")
run_lock = Lock()


def artifact(name: str) -> dict:
    path = ARTIFACTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


@lru_cache(maxsize=1)
def load_cases() -> dict:
    manifest = artifact("manifest")
    if not manifest or not (DATA / "test.json").exists():
        return {}
    rows = selected("test", manifest["selection"]["test"], manifest)
    return {row["id"]: row for row in rows}


@app.middleware("http")
async def protect(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def index():
    return FileResponse(site / "index.html", media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/project")
def project():
    followup = artifact("followup/evaluation") or artifact("followup/evaluation-release")
    followup_adaptation = artifact("followup/adaptation")
    return {
        "manifest": artifact("manifest"),
        "pilot": artifact("full") or artifact("pilot"),
        "training": artifact("training"),
        "adaptation": artifact("adaptation"),
        "followup": {"summary": followup.get("summary", []),
                     "completed": len(followup.get("results", [])), "planned": 400,
                     "adversarial": followup.get("robustness", []),
                     "results": [
                         {key: row.get(key) for key in ("case", "condition", "answer", "reference", "termination", "correct")}
                         for row in followup.get("results", []) if not row["correct"]
                     ]},
        "followup_training": artifact("followup/training"),
        "followup_adaptation": {"summary": followup_adaptation.get("summary", [])},
        "models": MODELS,
        "conditions": list(CONDITIONS),
        "data_available": bool(load_cases()),
    }


@app.get("/api/cases/{position}")
def case(position: int):
    cases = list(load_cases().values())
    if not 0 <= position < len(cases):
        raise HTTPException(404, "FinQA case is unavailable. Acquire the pinned dataset first.")
    row = cases[position]
    return {**public_document(document(row)), "step_count": action_count(row),
            "reference": row["qa"]["exe_ans"]}


class LiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position: int = Field(ge=0, le=15, strict=True)
    model: str = Field(max_length=32)
    condition: str = Field(max_length=24)


@app.post("/api/run")
async def live(request: Request):
    header_host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if origin and origin != f"http://{header_host}":
        raise HTTPException(403, "Origin must match this workbench")
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "JSON required")
    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > 2048:
            raise HTTPException(413, "Request is too large")
    try:
        payload = LiveRequest.model_validate_json(bytes(chunks))
    except ValueError as exc:
        raise HTTPException(422, "Invalid run configuration") from exc
    if payload.model not in MODELS or payload.condition not in CONDITIONS:
        raise HTTPException(422, "Configuration unavailable")
    cases = list(load_cases().values())
    if payload.position >= len(cases):
        raise HTTPException(404, "FinQA case unavailable")
    if not run_lock.acquire(blocking=False):
        raise HTTPException(409, "An inference request is already running")
    from starlette.concurrency import run_in_threadpool

    try:
        outcome = await run_in_threadpool(run_case, document(cases[payload.position]), payload.model, payload.condition)
        save(ARTIFACTS / "live" / f"{uuid4().hex}.json", outcome)
        return outcome
    finally:
        run_lock.release()
