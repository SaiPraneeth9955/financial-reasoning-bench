# Architecture and responsible AI

```mermaid
flowchart LR
  Source[Official FinQA JSON] --> Parse[Stable passage and row IDs]
  Parse --> Input[Question and report evidence]
  Parse --> Gold[Reference annotations]
  Input --> Rank[Document order or local ranked retrieval]
  Rank --> State[Bounded inference controller]
  State <--> Ollama[Local Ollama]
  State --> Tool[Decimal calculator and fixed SQL reads]
  Tool --> State
  State --> Trace[Persisted results and traces]
  Gold --> Score[Independent evaluator]
  Trace --> Score
  Score --> UI[FastAPI and TypeScript workbench]
  Trace --> UI
```

```mermaid
stateDiagram-v2
  [*] --> Retrieve
  Retrieve --> Abstain: no report evidence
  Retrieve --> Plan
  Plan --> Abstain: unavailable citations or uncertain
  Plan --> Execute
  Execute --> Verify: tool result
  Execute --> Repair: first rejected program
  Repair --> Execute: one retry
  Execute --> Abstain: rejection after retry
  Verify --> Answer: independent replay agrees
  Verify --> Repair: first replay failure
  Verify --> Abstain: retry budget exhausted
  Answer --> [*]
  Abstain --> [*]
```

- The inference boundary accepts a question and document evidence only. Official annotations are read by scoring code after inference. The adaptation training loop reads train labels and computes development loss on the frozen development subset.
- The model can select only allowlisted operations. The application validates the argument shape, source IDs and previous results. A model call may emit a maximum of five steps. Verification-enabled inference has at most one retry and ten tool attempts. Network calls go to a fixed loopback address with a socket timeout.
- SQL uses one parameterized query on an in-memory table, with SQLite query-only mode and an authorizer for allowed reads. Arithmetic uses Decimal and validates units and division. Rational replay independently checks results.
- The site renders model and source text as text nodes. Host and Origin checks restrict browser access, the live body is bounded, and CSP restricts asset and connection origins. Live output is saved locally. This service is designed for loopback use.
- Report prose is untrusted. Citation scope and tool constraints apply even when a model follows a supplied instruction incorrectly. Ambiguous units, table labels, unrecognized wording and repeated values remain possible failure modes. Injection tests are fixture-level measurements.

Traces persist declared plans, actual inputs, outputs, final statuses and token metrics. They omit hidden reasoning. Uses involving credit eligibility, investments or other consequential recommendations are outside the project scope.
