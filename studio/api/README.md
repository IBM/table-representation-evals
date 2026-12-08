# Studio execution API

The FastAPI application is `api.main:app`; see [contract v1](contract.md). It serves the built UI, primer documents, three real-data scenarios, dynamic model capabilities, asynchronous experiments, cooperative cancellation, persistent run history, complete trace/recipe exports, and replay with source/data/model identity checks.

Run commands below from `studio/` in the TEmBed checkout.

```sh
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Run records are stored in `artifacts/studio/runs.sqlite3`. Large exact corpus-token traces are content-addressed under `artifacts/studio/inputs/` and exposed through `/api/inputs/{hash}`. The normal response contains actual tokenized inputs for returned candidates and explicit links to the full corpus artifact. Changing a query, representation configuration, source content, model identity, code identity, or evaluation labels invalidates the corresponding completed-run cache. Candidate indexes depend only on source text and representation identity, never on labels.

Table/column/value/row retrieval uses a declared lexical control or isolated pinned neural encoders. Composed search exposes its table-to-column/value candidate restriction. Exact relation comparison preserves typed records and duplicate counts, while controlled structural comparisons freeze a bounded sample before reordering or shuffling. Witnesses are parameterized read-only count templates. Prediction delegates to frozen fitted artifacts and suppresses observed truth/error for edited records.

## Measured selection and evaluation

```sh
.venv/bin/python -m api.evaluate --scenario grounded-analytics --split development --level table --recipes tfidf,minilm,e5,granite --limit 16 --k 10
.venv/bin/python -m api.evaluate --scenario catalog-matching --split evaluation --level row --recipes tfidf,minilm,e5,granite --limit 24 --k 10
```

The evaluator selects cases by stable IDs within the predeclared development or held-out split, retains the full declared candidate corpus, attaches labels after ranking, and calls the benchmark metric implementation from the verified source tree. It saves evaluation manifests, per-case results, run IDs, and replay commands. Development runs populate `artifacts/studio/calibration.json`; held-out runs do not. Candidate recipes with measured development quality/cost can be selected under a warm-latency budget. An unmeasured deterministic fallback is explicitly labeled and never presented as an empirical recommendation.

Warm timing excludes index construction and omits the first query when later measurements exist. Cold/model/index/worker costs remain in individual traces. These are descriptive measurements on a bounded workload, not hard execution deadlines. Prediction artifacts carry their independent development/test metrics and split identity.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_api*.py' -v
```

Tests exercise cache identity, label/serving isolation, self-match/source filtering, target exclusion, what-if truth handling, replay drift, cancellation, SQL parameter binding, typed duplicate preservation, realized structural changes, and HTTP validation/export. Fixtures are explicitly synthetic test inputs, separate from the live real-data scenarios. Optional FastAPI native telemetry is disabled for the local/offline application; application provenance and phase timings are retained directly in traces.
