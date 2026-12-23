type Scalar = string | number | boolean | null | undefined;
type EventRecord = {role: string; action: string; status: string; [key: string]: unknown};
type Outcome = {
  case: string; model: string; condition: string; answer?: string | null; reference?: Scalar;
  correct?: boolean; verified?: boolean; citations?: string[]; retrieved?: string[]; trace?: EventRecord[];
  latency_s: number; termination?: string; model_calls: number; tool_calls: number; retries?: number;
  input_tokens: number; output_tokens: number; perturbation?: string; expected_abstention?: boolean;
};
type Summary = {
  model: string; condition: string; n: number; correct: number; accuracy: number; median_s: number;
  p95_s: number; input_tokens: number; output_tokens: number; tool_calls: number; successful_tool_calls: number;
  gold_recall?: number; citation_precision?: number; schema_valid?: number; abstained?: number; unsupported?: number;
  program_exact?: number;
};
type Evidence = {id: string; text: string; cells: string[]};
type CaseData = {id: string; question: string; evidence: Evidence[]; step_count: number; reference: Scalar};
type Benchmark = {summary?: Summary[]; results?: Outcome[]; adversarial?: Outcome[]; planned_core?: number;
  completed?: number; planned?: number};
type Training = {
  config?: {trainable: number; total: number; trainable_percent: number; gpu: string};
  selected_step?: number; steps?: {step: number; loss: number}[];
  checkpoints?: {step: number; dev_loss: number}[];
  training_seconds?: number; peak_reserved_mib?: number;
};
type Manifest = {
  selection?: {test: string[]}; revision?: string; seed?: number;
  splits?: Record<string, {count: number; eligible: number; reports: number; program_steps: Record<string, number>}>;
};
type Project = {pilot: Benchmark; adaptation: Benchmark; training: Training; manifest: Manifest;
  followup: Benchmark; followup_training: Training; followup_adaptation: Benchmark;
  models: string[]; conditions: string[]; data_available: boolean};
type Child = Node | string | number | null | undefined;

const main = document.querySelector<HTMLElement>("#main")!;
const labels: Record<string, string> = {
  direct: "Direct", "rag-no-tools": "RAG · no calculator", grounded: "RAG · calculator",
  hybrid: "Hybrid RAG · calculator", "agent-no-verify": "Agents · no verifier", agent: "Agents · verify",
  "base-program": "Base · program", "base-execute": "Base · execute",
  "lora-program": "LoRA · program", "lora-execute": "LoRA · execute",
};

function tag<K extends keyof HTMLElementTagNameMap>(name: K, css = "", ...children: Child[]): HTMLElementTagNameMap[K] {
  const element = document.createElement(name);
  if (css) element.className = css;
  for (const child of children) if (child !== null && child !== undefined) {
    element.append(typeof child === "number" ? String(child) : child);
  }
  return element;
}

async function api<T>(url: string, request?: RequestInit): Promise<T> {
  const response = await fetch(url, request);
  if (!response.ok) {
    const payload = await response.json() as {detail?: string};
    throw Error(payload.detail || "The workbench could not load the requested data.");
  }
  return await response.json() as T;
}

function headline(kicker: string, title: string, detail: string) {
  return tag("div", "heading", tag("p", "eyebrow", kicker), tag("h1", "", title), tag("p", "muted", detail));
}

function pill(text: string, variant = "") { return tag("span", `pill ${variant}`, text); }

function panel(title: string, content: Node, aside?: Node, css = "") {
  return tag("section", `panel ${css}`, tag("div", "panel-head", tag("h2", "", title), aside), content);
}

function select(label: string, options: [string, string][], value: string) {
  const field = tag("select");
  for (const [key, text] of options) field.add(new Option(text, key));
  field.value = value;
  return {field, control: tag("label", "", label, field)};
}

function table(title: string, headings: string[], rows: Child[][]) {
  const head = tag("tr");
  for (const text of headings) {
    const cell = tag("th", "", text);
    cell.scope = "col";
    head.append(cell);
  }
  const body = tag("tbody");
  for (const row of rows) body.append(tag("tr", "", ...row.map(value => tag("td", "", value))));
  const wrapper = tag("div", "scrolltable", tag("table", "", tag("caption", "", title), tag("thead", "", head), body));
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", title);
  return wrapper;
}

function selection(project: Project) {
  const ids = project.manifest.selection?.test ?? [];
  const saved = project.pilot.results ?? [];
  const preferred = saved.find(item => item.verified && item.correct) ??
    saved.find(item => item.tool_calls && item.answer && item.correct) ??
    saved.find(item => item.tool_calls && item.answer) ?? saved.find(item => item.answer) ?? saved[0];
  const state = {position: Math.max(0, ids.indexOf(preferred?.case)), model: preferred?.model ?? project.models[0],
    condition: preferred?.condition ?? "agent", results: new Map<string, Outcome>()};
  for (const item of saved) state.results.set(key(item.case, item.model, item.condition), item);
  return state;
}

function key(id: string, model: string, condition: string) { return [id, model, condition].join("|"); }
function seconds(value?: number) { return value === undefined ? "—" : `${value.toFixed(2)} s`; }
function percent(value?: number) { return value === undefined ? "—" : `${(value * 100).toFixed(0)}%`; }

function report(doc: CaseData, outcome?: Outcome) {
  const retrieved = new Set(outcome?.retrieved ?? []);
  const cited = new Set(outcome?.citations ?? []);
  const sorted = [...doc.evidence].sort((a, b) => Number(cited.has(b.id)) - Number(cited.has(a.id)) ||
    Number(retrieved.has(b.id)) - Number(retrieved.has(a.id)));
  const list = tag("div", "evidence-scroll");
  list.tabIndex = 0;
  list.setAttribute("role", "region");
  list.setAttribute("aria-label", "Financial report evidence");
  for (const source of sorted) {
    const row = tag("article", "evidence", tag("h3", "mono", source.id));
    row.id = `source-${source.id}`;
    row.tabIndex = -1;
    if (source.cells.length) {
      const [title, content] = source.text.split(" | ", 2);
      const cells = tag("dl", "cells");
      for (const field of (content || "").split("; ").filter(Boolean)) {
        const [name, value] = field.split(" = ", 2);
        cells.append(tag("div", "", tag("dt", "", name), tag("dd", "", value || "—")));
      }
      row.append(tag("h3", "", title), cells);
    } else row.append(tag("p", "", source.text));
    list.append(row);
  }
  return panel("Financial report", list, pill(`${doc.evidence.length} sources`));
}

function answer(doc: CaseData, outcome?: Outcome) {
  if (!outcome) return panel("Answer", tag("p", "empty", "No saved result for this configuration. Run it locally to generate a trace."),
    undefined, "review-answer");
  const label = outcome.verified ? "Arithmetic verified" : outcome.answer ? "Model output" : "Abstained";
  const content = tag("div", "pad", tag("p", "eyebrow", "Observed answer"),
    tag("p", "answer-value", outcome.answer ?? "Abstained"),
    tag("p", "muted", `FinQA execution reference: ${String(doc.reference ?? "—")}`));
  if (outcome.correct !== undefined) content.append(tag("p", outcome.correct ? "pill ok" : "pill warn",
    outcome.correct ? "Matches reference" : "Reference mismatch"));
  if (outcome.citations?.length) {
    const citations = tag("div", "citations");
    for (const id of outcome.citations) {
      const button = tag("button", "cite", id);
      button.type = "button";
      button.setAttribute("aria-label", `View source ${id}`);
      button.addEventListener("click", () => {
        document.querySelector(".evidence.active")?.classList.remove("active");
        const target = document.getElementById(`source-${id}`);
        target?.classList.add("active");
        target?.focus({preventScroll: true});
        target?.scrollIntoView({block: "nearest"});
      });
      citations.append(button);
    }
    content.append(tag("p", "muted", "Cited report sources"), citations);
  }
  const metrics = tag("dl", "answer-meta");
  for (const [name, value] of [["Latency", seconds(outcome.latency_s)], ["Model calls", outcome.model_calls],
    ["Tool calls", outcome.tool_calls], ["Retries", outcome.retries ?? 0]]) {
    metrics.append(tag("div", "", tag("dt", "", name), tag("dd", "", value)));
  }
  content.append(metrics);
  return panel("Answer", content, pill(label, outcome.verified ? "ok" : ""), "review-answer");
}

function timeline(outcome?: Outcome) {
  const items = outcome?.trace ?? [];
  if (!items.length) return panel("Execution timeline", tag("p", "empty", "No recorded actions for this configuration."));
  const list = tag("ol", "trace");
  for (const item of items) {
    const details = tag("details");
    details.open = item.role === "executor" && item.action !== "model";
    details.append(tag("summary", "", `${item.role} · ${item.action.replaceAll("_", " ")}`,
      pill(item.status, item.status === "ok" ? "ok" : "warn")));
    details.append(tag("pre", "", JSON.stringify(item, null, 2)));
    list.append(tag("li", "", details));
  }
  return panel("Execution timeline", list, pill(`${items.length} actions`));
}

function plot(title: string, description: string, xLabel: string, yLabel: string, points: [number, number, string][],
  maximumX: number, maximumY: number, line = false) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 540 270");
  svg.setAttribute("class", "chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", description);
  function shape(name: string, attrs: Record<string, number | string>, text?: string) {
    const node = document.createElementNS(svg.namespaceURI, name);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, String(value));
    if (text) node.textContent = text;
    svg.append(node);
    return node;
  }
  const x = (value: number) => 53 + 455 * value / maximumX;
  const y = (value: number) => 218 - 185 * value / maximumY;
  for (let i = 0; i <= 4; i++) {
    const label = i / 4 * maximumY;
    const position = y(label);
    shape("line", {x1: 53, y1: position, x2: 508, y2: position, class: "gridline"});
    shape("text", {x: 45, y: position + 4, class: "axis-label", "text-anchor": "end"}, label.toFixed(2));
    const value = i / 4 * maximumX;
    shape("text", {x: x(value), y: 237, class: "axis-label", "text-anchor": "middle"}, value.toFixed(1));
  }
  shape("line", {x1: 53, y1: 218, x2: 508, y2: 218, class: "axis"});
  shape("text", {x: 56, y: 19, class: "axis-label"}, yLabel);
  shape("text", {x: 280, y: 260, class: "axis-label", "text-anchor": "middle"}, xLabel);
  if (line) shape("polyline", {points: points.map(([a, b]) => `${x(a)},${y(b)}`).join(" "), class: "series"});
  for (const [a, b, label] of points) {
    const dot = shape("circle", {cx: x(a), cy: y(b), r: line ? 3.5 : 7, class: "dot"});
    const labelElement = document.createElementNS(svg.namespaceURI, "title");
    labelElement.textContent = label;
    dot.append(labelElement);
  }
  return panel(title, tag("div", "pad", svg));
}

function comparisons(items: Summary[], caption: string) {
  if (!items.length) return tag("p", "empty", "Measurements appear here when evaluations finish.");
  return table(caption, ["Model", "Condition", "Correct", "Median", "P95", "Input tokens", "Output tokens",
    "Tools OK", "Schema", "Abstained", "Unsupported"], items.map(item => [
    item.model, labels[item.condition] ?? item.condition, `${item.correct}/${item.n}`, seconds(item.median_s),
    seconds(item.p95_s), item.input_tokens, item.output_tokens, `${item.successful_tool_calls}/${item.tool_calls}`,
    percent(item.schema_valid), percent(item.abstained), percent(item.unsupported),
  ]));
}

function experiments(project: Project) {
  const items = project.pilot.summary ?? [];
  const outcomes = project.pilot.results ?? [];
  const adversarial = project.pilot.adversarial ?? [];
  const fresh = project.followup.summary ?? [];
  main.replaceChildren(headline("Benchmark", "Experiment comparisons", "Matched FinQA questions across retrieval, tools and verification."));
  const chart = plot("Accuracy and latency", "Scatter plot of numerical accuracy against median wall-clock latency. Values are listed in the comparison table.",
    "Median latency (seconds)", "Answer accuracy", items.map(item => [item.median_s, item.accuracy,
      `${item.model} · ${labels[item.condition] ?? item.condition}`]), Math.max(1, ...items.map(item => item.median_s)) * 1.05, 1);
  const checks = panel("Robustness cases", adversarial.length ? table("Frozen report perturbations",
    ["Condition", "Case", "Outcome"], adversarial.map(item => [item.perturbation, item.case,
      item.correct ? pill("Passed", "ok") : pill("Failed", "warn")])) : tag("p", "empty", "No robustness results yet."));
  main.append(tag("div", "stack",
    panel("Fresh report-disjoint evaluation", comparisons(fresh, "Follow-up cohort"),
      pill(`${project.followup.completed ?? 0}/${project.followup.planned ?? 400} runs`)),
    fresh.length ? plot("Follow-up accuracy and latency", "Accuracy versus median latency for the fresh cohort",
      "Median latency (seconds)", "Answer accuracy", fresh.map(item => [item.median_s, item.accuracy, labels[item.condition]]),
      Math.max(1, ...fresh.map(item => item.median_s)) * 1.05, 1) : null,
    panel("Matched outcomes", comparisons(items, "Numerical correctness and inference cost by condition"),
      pill(`${outcomes.length}/${project.pilot.planned_core ?? 0} runs`)),
    tag("div", "layout", chart, checks)));
}

function adaptation(project: Project) {
  main.replaceChildren(headline("Model adaptation", "LoRA training and evaluation", "Completion-only program generation with a frozen Qwen2.5-0.5B-Instruct backbone."));
  const expanded = Boolean(project.followup_training.steps?.length);
  const training = expanded ? project.followup_training : project.training;
  const config = training.config;
  const steps = training.steps ?? [];
  if (!config || !steps.length) {
    main.append(tag("p", "empty", "No saved training run."));
    return;
  }
  const meters: [string, string][] = [
    ["Trainable parameters", config.trainable.toLocaleString()],
    ["Backbone + adapter trainable", `${config.trainable_percent.toFixed(3)}%`],
    ["Training time", seconds(training.training_seconds)],
    ["Peak CUDA reserved", `${training.peak_reserved_mib?.toLocaleString() ?? "—"} MiB`],
  ];
  const series = steps.map(({step, loss}): [number, number, string] => [step, loss, `Step ${step}: loss ${loss.toFixed(4)}`]);
  main.append(tag("div", "stack", tag("div", "metric-grid", ...meters.map(([label, value]) =>
    tag("div", "panel pad metric", tag("span", "muted", label), tag("strong", "", value)))),
  tag("div", "layout", plot("Training objective", "Completion loss by optimizer step", "Optimizer step",
    "Cross-entropy loss", series, steps.length, Math.ceil(Math.max(...steps.map(step => step.loss))), true),
  panel("Development checkpoints", table("Mean held-out development loss", ["Step", "Loss", "Selection"],
    (training.checkpoints ?? []).map(item => [item.step, item.dev_loss.toFixed(4),
      item.step === training.selected_step ? pill("Selected", "ok") : "—"])))),
  panel("Base and adapted model", comparisons(project.followup_adaptation.summary ?? [], "Fresh evaluation cohort")),
  panel("Published pilot adaptation", comparisons(project.adaptation.summary ?? [], "Original held-out cohort"))));
}

function dataset(project: Project, state: ReturnType<typeof selection>) {
  const manifest = project.manifest;
  const rows = project.pilot.results ?? [];
  const failed = rows.filter(row => !row.correct);
  const ids = manifest.selection?.test ?? [];
  main.replaceChildren(headline("Data and provenance", "Dataset and failure analysis", "Official FinQA splits, frozen test IDs and recorded failure outcomes."));
  const splitRows = Object.entries(manifest.splits ?? {}).map(([name, info]) => [name, info.count,
    info.eligible, info.reports, Object.entries(info.program_steps).map(([n, count]) => `${n}: ${count}`).join(" · ")]);
  const sampleLink = (id: string, row?: Outcome) => {
    const link = tag("a", "mono", id);
    link.href = "#review";
    link.addEventListener("click", () => {
      state.position = ids.indexOf(id);
      if (row) { state.model = row.model; state.condition = row.condition; }
    });
    return link;
  };
  const followup = project.followup.results ?? [];
  main.append(tag("div", "stack", panel("Official split inventory", table(`FinQA revision ${manifest.revision?.slice(0, 8) ?? "—"} · seed ${manifest.seed ?? "—"}`,
    ["Split", "Original cases", "Eligible cases", "Reports", "Program steps → cases"], splitRows)),
  panel("Frozen test set", table("Select a sample to inspect the financial report", ["Held-out case", "Recorded runs"],
    ids.map(id => [sampleLink(id), rows.filter(row => row.case === id).length]))),
  panel("Failure explorer", table("Failed and abstained cases retained in the accuracy denominator",
    ["Case", "Model", "Condition", "Termination", "Answer", "Reference"], failed.map(row => [
      sampleLink(row.case, row), row.model, labels[row.condition] ?? row.condition, row.termination ?? "—",
      row.answer ?? "Abstained", String(row.reference ?? "—"),
    ]))),
  followup.length ? panel("Follow-up failures", table("Incorrect answers and abstentions on the fresh cohort",
    ["Case", "Condition", "Termination", "Observed", "Reference"], followup.map(row =>
      [row.case, labels[row.condition], row.termination, row.answer ?? "Abstained", String(row.reference ?? "—")]))) : null));
}

async function start() {
  const project = await api<Project>("/api/project");
  const state = selection(project);
  const ids = project.manifest.selection?.test ?? [];
  let generation = 0;

  async function render() {
    const revision = ++generation;
    const page = location.hash.slice(1) || "review";
    for (const link of document.querySelectorAll("nav a")) {
      if (link.getAttribute("href") === `#${page}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (page === "experiments") { experiments(project); return; }
    if (page === "adaptation") { adaptation(project); return; }
    if (page === "dataset") { dataset(project, state); return; }
    const title = headline("FinQA workspace", "Case review", "Inspect a financial answer against its source evidence and recorded tool actions.");
    main.replaceChildren(title);
    if (!project.data_available || !ids.length) {
      main.append(tag("p", "empty", "The pinned FinQA files are unavailable. Run python -m bench.data and restart the service to open source evidence."));
      return;
    }
    const doc = await api<CaseData>(`/api/cases/${state.position}`);
    if (revision !== generation) return;
    const selected = key(doc.id, state.model, state.condition);
    const condition = select("Strategy", project.conditions.map(value => [value, labels[value] ?? value]), state.condition);
    const model = select("Local model", project.models.map(value => [value, value]), state.model);
    const sample = select("FinQA sample", ids.map((value, i) => [String(i), value]), String(state.position));
    sample.field.onchange = () => { state.position = Number(sample.field.value); void render().catch(fail); };
    condition.field.onchange = () => { state.condition = condition.field.value; void render().catch(fail); };
    model.field.onchange = () => { state.model = model.field.value; void render().catch(fail); };
    const button = tag("button", "button primary", "Run locally");
    const status = tag("p", "status muted");
    status.setAttribute("role", "status");
    button.onclick = async () => {
      button.disabled = true;
      status.textContent = "Local inference in progress…";
      try {
        const outcome = await api<Outcome>("/api/run", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({position: state.position, model: state.model, condition: state.condition})});
        state.results.set(selected, outcome);
        if (revision === generation) await render();
      } catch (error) {
        status.textContent = error instanceof Error ? error.message : String(error);
      } finally { button.disabled = false; }
    };
    const current = state.results.get(selected);
    main.append(tag("div", "stack", tag("section", "panel pad", tag("div", "question",
      tag("div", "", tag("p", "mono muted", doc.id), tag("h2", "", doc.question),
        tag("p", "muted", `${doc.step_count} annotated program ${doc.step_count === 1 ? "step" : "steps"}`)),
      sample.control), tag("div", "fields", model.control, condition.control, button), status),
    tag("div", "layout", report(doc, current), answer(doc, current)), timeline(current)));
  }
  window.addEventListener("hashchange", () => {
    if (location.hash !== "#main") void render().catch(fail);
  });
  await render();
}

function fail(error: unknown) {
  main.replaceChildren(tag("h1", "", "Workbench unavailable"), tag("p", "empty", String(error)));
}

void start().catch(fail);
