# TEmBed Studio UI

The shared React/TypeScript workbench consumes the [Studio API contract](../api/contract.md). It provides three scenarios, real source previews, recipe comparison, structural challenges, prediction inspection, progressive guidance, actual run evidence, history, replay, and JSON export. The learning lab opens without resetting the selected experiment.

From the TEmBed repository root:

```sh
cd studio/ui
npm ci
npm run dev
```

The development server uses `http://127.0.0.1:5173` and proxies `/api` and `/docs` to the Python service on port 8000. Run `npm run build` to type-check and produce `ui/dist/` for the backend's static-file server. The UI contains no simulated model results and has no cloud or external runtime dependencies.

See [validation](../docs/validation.md) for test commands and interpretation limits. The frontend never imports upstream benchmark internals; scenario data and computed evidence come from the service.

The **Focus workspace** control keeps all three task tabs visible and compacts the overview/table preview for presentations. It never changes the actual input sample or saved experiment. Workflow scope explicitly distinguishes discovery-driven execution from a user-bound table; browsing source tables does not change that scope. Prediction distributions summarize frozen held-out evidence and remain separate from edited-record predictions.

To exercise the actual production UI with Playwright/Chromium installed in your Python environment, run the following from `studio/`:

```sh
python ui/tests/browser_smoke.py
python ui/tests/browser_insights.py
python ui/tests/browser_cancellation.py
python ui/tests/browser_polish.py
```

The first script covers all three scenario flows, state preservation, export/replay, what-if semantics, and responsive layouts. The second verifies the final operator plan and measured distributions, and captures compact actual-result figures. The cancellation script checks a real cooperative stop. All require the prepared backend and public model artifacts; none stubs model execution. Reports and figures are written to `artifacts/ui-check/`.

The polish check uses the genuine saved runs produced by `browser_insights.py` for structural and prediction captures. It also computes fresh retrieval and catalog runs, checks saved-result versus changed-control state, keyboard scrolling, modal focus restoration, and recovery from an intentionally failed history request. Desktop captures at 1600 and 1280 pixels and mobile captures are written with a `polished-` prefix. See [validation](../docs/validation.md).
