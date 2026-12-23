# Engineering acceptance

| Area | Observed evidence |
|---|---|
| Source and split integrity | Three pinned FinQA SHA-256 hashes and disjoint issuer/year groups for frozen selections |
| Genuine inference | Development smoke result 637 ÷ 5.0 = 127.4. Live Dominion case returned 12% using two model calls, one tool call and successful independent replay |
| Training and reload | 24 optimizer updates, 96 changed trainable tensors, step 12 saved and reloaded by digest for eight held-out comparisons |
| Numerical and tool behavior | 14 unit and integration tests passed, covering parsing, units, SQL scope, unsupported operations, program-length bounds, recovery, source validation and evaluator scoring |
| Frontend | Strict TypeScript type check and production build. Real Chromium walkthrough included keyboard source navigation, four desktop views, two mobile views, and zero detected page errors or horizontal document overflow |
| Accessibility | axe found zero violations in six tested states. Lighthouse desktop accessibility scored 100 with 53 passing audits across its reported categories. Dedicated screen-reader testing remains open |
| Performance | Chrome DevTools recorded 120 ms LCP and 0.00 CLS on one unthrottled local cold navigation before the dependency refresh. The final Playwright navigation recorded 184.7 ms load, 7,277 CSS and 19,016 JS transfer bytes. These are loopback lab observations |
| Dependency advisories | npm audit reported zero vulnerabilities. pip-audit reported no known vulnerabilities for resolved PyPI packages in the workbench environment. It skipped the local project package. The separate ML environment was outside this package audit |
| Result reconciliation | The report script matched all 56 Ollama and 32 adaptation rows to frozen IDs and recomputed the published summaries |
| Release scope | Git excludes raw splits, weights, adapter checkpoints, live traces, credentials, workstation data and private prep |

Screenshots contain attributed FinQA excerpts. [Chen et al. and FinQA](https://github.com/czyssrs/FinQA)

Run the deterministic checks with `ruff check bench tests scripts`, `python -m pytest`, `npm --prefix site run typecheck`, and `npm --prefix site run build`. `python -m scripts.report` validates the published experiment JSON.

For browser reproduction, start the workbench, install Playwright and `@axe-core/playwright` in a tooling directory, and set `FRB_BROWSER_TOOLING` to that directory's `node_modules`. Run `node scripts/browser.mjs`. The default target is port 8792. Set `FRB_URL` to use a different loopback port. Playwright requires installed Chromium and FFmpeg artifacts for recording.

The service accepts frozen FinQA questions. Arbitrary document upload and document-wide SQL querying remain outside the implementation. The test sample is small, and diagnosis of annotation coverage, semantic entailment, pricing, fairness and reliability would need additional evaluation.
