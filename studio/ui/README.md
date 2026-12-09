# TEmBed Studio UI

The shared React/TypeScript workbench consumes the [Studio API contract](../api/contract.md). It opens with six use-case intents and a five-step planner, with a direct benchmark entrance for experienced users. Reviewed plans can bind prepared, imported or constructed datasets and become reusable local scenarios. Three task-family renderers handle analytics, record retrieval and numeric prediction. Bounded comparison reports expose coverage, paired differences, costs and case traces; transfer tools support reviewed TEmBed configurations and portable reproduction. The learning lab opens without resetting the selected experiment.

From the TEmBed repository root:

```sh
cd studio/ui
npm ci
npm run dev
```

The development server uses `http://127.0.0.1:5173` and proxies `/api` and `/docs` to the Python service on port 8000. Run `npm test` for frontend contract helpers and `npm run build` to type-check and produce `ui/dist/` for the backend's static-file server. Displayed experiment results come from service execution; synthetic primer illustrations and constructed-data origin are explicitly marked. The application has no cloud or external runtime dependency.

See [validation](../docs/validation.md) for test commands and interpretation limits. The frontend never imports upstream benchmark internals; scenario data and computed evidence come from the service.

The [static public edition](../docs/static-deployment.md) reuses the result, evidence, and comparison views with a checksummed, read-only publication adapter. After exporting a collection, `npm run build:static` writes `dist-static/` for GitHub Pages or another static host. It includes no API or model runtime. `tests/browser_static.py` verifies the exported site and its downloads under a repository subpath.

The **Focus workspace** control keeps the scenario catalog available and compacts the overview/table preview for presentations. It never changes the actual input sample or saved experiment. Scenarios and task renderers are derived from registry descriptors rather than a fixed three-tab list. Workflow scope explicitly distinguishes discovery-driven execution from a user-bound table; browsing source tables does not change that scope. Prediction distributions summarize frozen held-out evidence and remain separate from edited-record predictions.

To exercise the actual production UI with Playwright/Chromium installed in your Python environment, run the following from `studio/`:

```sh
python ui/tests/browser_smoke.py
python ui/tests/browser_insights.py
python ui/tests/browser_cancellation.py
python ui/tests/browser_polish.py
```

The first script checks the use-case landing and benchmark entrance, then the original three prepared scenario flows, state preservation, export/replay, what-if semantics and responsive layouts. The second verifies the operator plan and measured distributions and captures actual-result figures. The cancellation script checks a real cooperative stop. All require the prepared backend and public model artifacts; none stubs model execution. Reports and figures are written to ignored `artifacts/ui-check/`.

The scripts select stable scenario IDs, so adding imported or custom scenarios does not change which dataset they execute. The original smoke tour does not cover every planner/import/generation path. The [validation guide](../docs/validation.md) lists additional workflow checks for changes to those surfaces; helper tests alone do not establish browser integration.

The polish check uses the genuine saved runs produced by `browser_insights.py` for structural and prediction captures. It also computes fresh retrieval and catalog runs, checks saved-result versus changed-control state, keyboard scrolling, modal focus restoration, and recovery from an intentionally failed history request. Desktop captures at 1600 and 1280 pixels and mobile captures are written with a `polished-` prefix. See [validation](../docs/validation.md).
