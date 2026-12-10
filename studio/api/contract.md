# Studio API contract v1

The Python app is `api.main:app`. All endpoints use `/api`; the built frontend and `/docs/primers/` are served by the same process. Run bodies are versioned JSON and contain actual computed results, not assumed model outcomes. The current run-trace schema is 1.2.

## Discovery

- `GET /api/health`: `{status, version, benchmark, data_status, workers}`.
- `GET /api/scenarios`: `{scenarios: ScenarioSummary[]}`.
- `GET /api/scenarios/{id}`: `ScenarioDetail`.
- `GET /api/scenarios/{id}/records?table_id=...&offset=0&limit=100`: `{records, total, offset, limit}`.
- `GET /api/scenarios/{id}/records/{record_id}`: one record with its table/source coordinates.
- `GET /api/capabilities?scenario_id=...`: `{recipes: Recipe[], operations, trace_schema_version}`; predictor readiness is scoped to that scenario's dataset.
- `GET /api/tasks`: versioned task descriptors and their supported operations/levels.
- `GET /api/datasets`: registered dataset packages, independently of local preparation.

`ScenarioSummary` includes `{id,title,subtitle,question,description,data_status,dataset,counts,operations,primer_url,task_id,dataset_id,task_family,renderer}`. Navigation and controls use the registry descriptors; scenario identifiers are not a fixed enumeration. `data_status` is `ready`, `unavailable`, or `preparing`; an unavailable dataset has an explanation. Registration alone does not establish preparation, model availability, or measured quality.

`ScenarioDetail` adds `tables`, `records`, `examples`, `guide`, `metadata`, `default_request`. Each table is `{id,name,columns:[{id,name,type}],rows:[{id,values:{column_id:value},source?}],row_count,preview_limit}`. Detail contains bounded previews, not necessarily all candidates. `records` provides representative/selectable records `{id,label,values,table_id,source?}`. An example is `{id,title,query?,record_id?,table_id?,witness?}`. Guide steps are `{title,body}`. `metadata` preserves acquired source/data/split provenance.

`Recipe`: `{id,label,kind,operations,levels,available,description,reason?,metadata?}`. `kind` is `lexical`, `embedding`, `exact`, or `predictor`. Initial retrieval IDs: `tfidf`, `minilm`; exact structure control: `exact`. Prediction IDs come from the prepared artifact. An unavailable recipe remains visible with its reason.

## Execute, inspect, replay, export

`POST /api/runs` accepts:

```json
{
  "scenario_id": "grounded-analytics",
  "operation": "search",
  "recipe_ids": ["tfidf", "minilm"],
  "query": "customer order quantities",
  "phrase": null,
  "level": "table",
  "table_id": null,
  "record_id": null,
  "example_id": null,
  "evaluation_query_id": null,
  "k": 5,
  "transformation": "none",
  "column_id": null,
  "seed": 19,
  "candidate_scope": "all",
  "serialization": "headers",
  "feature_overrides": {},
  "witness": null,
  "policy": "fixed",
  "evaluation_mode": "annotated",
  "evaluation_split": null,
  "budget_ms": null
}
```

Operations are `search`, `compare`, `predict`. Search levels: `table`, `column`, `cell`, `row`, `workflow`. A workflow executes table discovery then column/value grounding in explicit selected candidate scope. A catalog record supplies the query when `query` is empty. Transformations: `none`, `rows`, `columns`, `shuffle`. `candidate_scope` is `all` or `cross_source`; `serialization` is `headers` or `values`. `policy` is `fixed` (execute selected recipes) or `task_aware` (use measured development evidence if available, disclose the fallback otherwise). Budgets are measured selection constraints, not hard real-time guarantees.

`evaluation_query_id` is optional research-runner provenance. It associates labels only when the supplied query exactly matches that original annotated question. Edited queries or arbitrary selected phrases cannot silently inherit old annotations. A cell/value operation retrieves actual deduplicated source values using an explicitly contextualized text recipe; it is not presented as the benchmark's contextual cell-pooling implementation.

For task-aware workflows, `selection.operator_plan` contains `{stage,level,recipe_id,recipe_ids,decision,calibration_scope,live_scope,scope_transfer}` per operator. A null `table_id` explicitly lets discovery select the downstream table; selecting an example does not override this. An explicit binding is recorded as user/example supplied. Column and value operators independently search that table. The warm budget applies per operator, not to the workflow sum; transferring global development profiles to a restricted live scope is visibly disclosed.

Development profiles must include a matching `calibration_identity`: the selected task/dataset execution identity, data hash, operation, level, cutoff, serialization, candidate scope, and explicit table binding. Unbound legacy profiles are not treated as measured recommendations. Re-evaluate the intended development workload to produce a compatible profile; otherwise selection reports its deterministic availability fallback.

Prediction selection instead uses its verified dataset-specific fitted manifest and development split. It binds target, feature schema, preparation, fitting implementation, model identity and split; retrieval cutoffs and candidate rules are not asserted as measured prediction protocols. Held-out errors do not enter recipe selection.

`evaluation_mode` is `annotated` or `exploration`; exploration withholds label-based quality and cannot select a recipe from quality calibration. Optional `evaluation_split` is `development` or `evaluation` and filters annotations while preserving serving candidates. Prediction exposes held-out evaluation rows and rejects development inference. Structural comparison retains its executable oracle even without relevance judgments.

For compare, `witness` may be `{filters:[{column_id:"name",value:"Asha"}]}`. It is a parameterized, read-only count template, never arbitrary SQL. The sample is frozen before applying a transformation. For prediction, `feature_overrides` trigger an explicit what-if state with no observed target or per-record error.

The endpoint returns a `RunTrace`, usually HTTP 202 with `status:"queued"`. Poll `GET /api/runs/{id}` until terminal. `POST /api/runs?wait=true` executes synchronously for scripts/tests. A matching completed run may immediately return a new `execution:"cached"` trace. `POST /api/runs/{id}/cancel` cooperatively cancels queued/running work. Cancellation can wait for an in-flight encoder call to return.

`GET /api/runs?limit=20` returns `{runs:[RunTrace]}`. `POST /api/runs/{id}/replay` recomputes the original immutable request and checks data/recipe identity. `GET /api/runs/{id}/export` downloads the full trace. Exports contain no dataset bytes beyond the disclosed case/model inputs; source manifests identify the remaining artifacts.

Replay also checks source and evaluation identity. Schema 1.1 uses separate benchmark source and Studio runtime/specification content hashes; the overall repository revision remains provenance. UI/documentation-only commits do not by themselves change computational identity. Historical schema 1.0 standalone traces lack the benchmark source-hash contract and are rejected for replay with an explicit legacy-provenance message; use their original archived checkout. See [migration](../docs/migration.md). `GET /api/runs/{id}/recipe` exports a compact recipe, and `GET /api/inputs/{sha256}` downloads exact corpus input/token evidence referenced by the trace. Neural and lexical corpus caches persist as checksum-verified NPZ plus JSON, without pickle. Returned-candidate model inputs stay directly inspectable; large full-corpus input arrays are not repeated in each polled response.

## RunTrace

```text
schema_version: "1.2"
id, scenario_id, task_id, task_family, dataset_id, operation, created_at
status: queued | running | completed | failed | cancelled
execution: computed | cached
progress: {phase, completed, total}
request: validated original request
results: Result[]
outcome: {title,summary,...task-specific}
evidence: {inputs,candidate_scope,labels,metrics,transformations,...}
provenance: {studio,benchmark,data,recipe_identity,content_hash,execution_identity}
timings: {total_ms, phases: {...}}
selection: {policy,selected_recipe_ids,reason,evidence,...}
warnings: string[]
errors: [{recipe_id?,message}]
cached_from: id | null
replay_of: id | null
```

Every `Result` has `recipe_id,label,kind,status,duration_ms,metadata`. Retrieval results add `level,query,ranked_items:[{id,label,rank,score,level,table_id,row_id?,column_id?,value?,values?,source?,annotation?}],candidate_count,metrics`. Structure results add `similarities:{original,reordered,shuffled},triplet_margin,triplet_pass,exact:{relation_equal,column_multisets_equal},before,after,witness,transformation`. Prediction results add `prediction,actual,error,absolute_error,unit,record_id,features,what_if,metrics` where metrics are held-out aggregates with their split/source, never fabricated per-edit outcomes. Optional/unsupported values are null rather than invented.

Schema 1.2 additionally binds each run to its selected task and dataset contract. Catalog titles and unrelated scenario additions do not change this identity. Contract drift during computation or replay is rejected. Older saved traces remain readable as recorded; adding a new schema does not upgrade their evidence or remove source/runtime replay restrictions.

Scores are within-recipe values. `annotation` is attached after ranking for evaluation, never an input to index construction. `evidence.inputs` contains actual serialized input and coverage; preview omission is disclosed. Failed recipes remain explicit even if others succeed. A successful run with one or more failed recipes has `status:"completed"` and nonempty errors/warnings; an all-failed run has `status:"failed"`.

## Plans, intake, comparisons, and transfer

- [Plans](../docs/planning.md): use-case discovery, reviewed previews, local drafts, and reusable scenarios under `/api/plans`.
- [Record intake](../docs/data-import.md): bounded CSV inspection, preview, and immutable publication under `/api/datasets/records`.
- [Numeric intake](../docs/regression-data.md): preview and immutable publication under `/api/datasets/regression`; fitting is dataset-specific.
- [Controlled examples](../docs/generated-examples.md): optional generator capabilities, reviewed preview/publication, and one-factor robustness setup under `/api/generation`.
- [Comparisons](../docs/comparisons.md): bounded preview/create/list/inspect/cancel/export under `/api/experiments`.
- [Benchmark and portable transfer](../docs/benchmark-bridge.md): upstream catalog/import/export under `/api/benchmark`; run bundles at `/api/runs/{id}/bundle`; portable inspection/reproduction at `/api/experiments/inspect` and `/api/experiments/reproduce`.

Dataset, generation, benchmark, and experiment JSON request bodies have a 32 MiB ingress bound, with tighter per-file, generation and matrix bounds in their typed contracts. Portable data inclusion is opt-in. Reproduction uses a fresh directory and process and distinguishes readiness from verified equality of supported task outputs.
