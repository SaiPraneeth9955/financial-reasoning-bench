# Workbench interface

The primary reader is an ML researcher inspecting how a financial answer was produced. A portfolio reviewer should be able to move from a measured result to an individual case, examine its sources, and determine whether a calculator actually ran.

## Product references

- LangSmith makes a trace the unit of debugging and exposes individual operations within an application run. Financial Reasoning Bench uses a chronological action inspector for the current case. [LangSmith Observability](https://docs.langchain.com/langsmith/observability)
- Arize Phoenix integrates datasets, evaluation and traces. The workbench keeps the selected sample while changing between evidence and reasoning views. [Arize Phoenix](https://arize.com/docs/phoenix)
- Weights & Biases associates series with a measured step and makes runs comparable on consistent axes. The adaptation view plots optimizer steps and provides a separate development checkpoint table. [W&B line plots](https://docs.wandb.ai/models/app/features/panels/line-plot)

## Direction

A dense comparison matrix gives experienced researchers fast access to all outcomes but makes evidence verification cumbersome in narrow windows. The chosen document workspace gives report passages and model output equal prominence, with horizontal navigation for runs and adaptation. The matrix remains available in the experiments view.

- Canvas #f5f7fb, surface #fff, text #18243a, muted text #4b5b73, emphasis #304fc6, border #dce3ee. Use color alongside explicit result labels.
- Native system sans for reading, a system monospace for evidence IDs and metrics. Use 28–34 px headings, 14–16 px content, and a 4 px spacing scale.
- Header contains the product and workspace navigation. The review view starts with the selected question, then the report and answer split, then the full-width execution timeline.
- Evidence IDs are keyboard-operable linked controls and focus the matching passage or row. The small layout stacks panes and wraps global navigation. Dense results tables retain a horizontally scrollable region with a keyboard focus target.
- Real persisted records supply all metrics. Missing data receives a textual empty state. Polite status announcements cover live evaluation. No third-party runtime assets are required.
