# Architecture and component boundaries

Studio starts from a [use-case catalog and reviewed plan](planning.md) or a direct benchmark workspace. Both entrances share the same task, dataset, recipe and execution contracts. A custom scenario binds an existing task to a compatible dataset and reviewed defaults; it does not introduce executable code. Within the workspace, users can move from an outcome to optional explanation and technical evidence without losing the selected record, transformation or run.

```mermaid
flowchart LR
  Planner[Use-case catalog and plan builder] --> UI[Shared task workspace]
  Direct[Direct benchmark entrance] --> UI
  Primer[Primer docs and learning lab] <--> UI
  UI --> API[Validated local API]
  API --> Registry[Task, dataset, scenario and recipe contracts]
  Intake[CSV intake and optional controlled generation] --> Registry
  API --> Suites[Bounded comparisons and paired reports]
  Suites --> Engine[Task execution and selection]
  API --> Engine
  Engine --> Adapter[Studio integration adapter]
  Adapter --> Workers[Isolated persistent workers]
  Workers --> Benchmark[Shared TEmBed source]
  Engine --> Store[Versioned data and indexes]
  Engine --> Trace[Evidence and replay records]
  API --> Transfer[Benchmark bridge and portable reproduction]
  Transfer --> Trace
  Packages[Prepared, imported and constructed packages] --> Registry
  Packages --> Store
```

This architecture is implemented locally. React/TypeScript serves the shared workspace; FastAPI validates and schedules jobs; SQLite persists traces; verified NPZ/JSON stores candidate indexes; spawned model workers isolate native libraries and incompatible dependencies. Studio lives under `studio/` in the same Git checkout as the benchmark, with an explicit source adapter and independent installation. See the [API contract](../api/contract.md), [worker boundary](../workers/README.md), and [validation](validation.md).

## Shared contracts

| Contract | Required information |
| --- | --- |
| Object reference | Dataset/version, database/table, representation level, stable row/column/value IDs, source coordinates |
| Recipe | Code/checkpoint revision, input serialization, level, query mode, normalization, frozen sample IDs, token limits, preprocessing, supported operations, device |
| Run trace | Actual inputs, candidates, ranked IDs and scores or predictions, transforms and seeds, label provenance, per-phase costs, failures, execution state, content hashes |
| Task specification | Supported operations and levels, candidate protocol, metrics, transformations and task-family renderer |
| Dataset package | Version, origin, supported tasks, approved preparation handler and separate serving/evaluation artifacts |
| Scenario template | Title, guidance, task/dataset bindings and reviewed request defaults |
| Experiment and report | Fixed cases, variants and protocol identities; every cell status, scored denominators, costs and inspectable runs |
| Prediction artifact | Immutable train/dev/test IDs, target exclusion, fitted preprocessing, model artifact hash, seed, training recipe, held-out predictions |

The implemented trace schema is version 1.2; catalog and experiment contract schemas are version 1.0. The registry dispatches the `analytics`, `record_retrieval` and `regression` task families. Five curated data packages, imported packages and private scenarios use those same renderers. The enrichment use-case entry describes upstream support and does not claim an installed interactive adapter. See [catalog contracts](catalog.md).

Record intake validates two CSV sources, identifier/feature mappings, sparse pair judgments and supplied splits before immutable publication. Numeric intake validates features, targets, units and explicit splits; each dataset then needs its own fitted predictor. Optional constructed generation runs in a bounded isolated Mimesis environment and publishes through the record contract. Data origin, label origin and generation lineage remain visible in the ordinary reports. See [record import](data-import.md), [numeric import](regression-data.md) and [controlled examples](generated-examples.md).

## Execution boundary

The frontend calls a small Python API. Workers load only compatible model dependencies, remain warm, and return complete traceable outputs. Training and corpus/index preparation run offline; interactive requests perform bounded encoding, search, inference, or controlled comparison. Start with auditable exact vector search for the bounded corpus and verify agreement with the upstream reference ranking.

Gold labels are read by evaluation, never by serving-index construction. A prediction target is hidden from inference even if the UI reveals it later for scoring. Cached results require matching input/data/recipe identities. The UI labels computed, cached, and published-reference results separately; primer examples carry a fourth, explicit **synthetic illustration** label.

The plan builder withholds quality when the declared goal and available truth do not agree. The comparison runner freezes cases and identities at preview, retains every planned outcome, and reports per-protocol quality, paired exclusions, costs and ranking disagreements. Constructed comparisons pair the same latent cases across one-factor variants; invalidated labels and unmatched queries stay unscored. Cancellation and per-cell deadlines are cooperative while an active worker finishes.

The benchmark bridge exports reviewed mappings as new upstream configurations and inspects supplied aggregate results without executing them. Portable bundles preserve raw JSON, optional included data, prerequisites and expected output signatures. Supported fixed retrieval and structural runs can be recomputed in a fresh process without the original run database; prediction and measured-selection bundles retain restoration prerequisites. No bundle supplies arbitrary executable code or model files. See [comparisons](comparisons.md) and [transfer contracts](benchmark-bridge.md).

## Component boundaries

- Benchmark: encoders, dataset preparation, task definitions, reference metrics and runners, reusable correctness fixes.
- Studio: teaching, scenario packages, UI/API, worker wrappers, selection policy, interactive traces, deployment, and application checks.
- Artifact storage: downloaded data, weights, indexes, fitted predictors, and run bundles, addressed by version and hash.

The enclosing source checkout preserves the benchmark’s path-based loading and configuration discovery. `benchmark-source.json` declares the boundary; each run records the combined repository revision and separate benchmark/Studio content identities. The frontend never imports upstream Python, and the API does not accumulate model-specific imports. Studio setup uses its own dependency locks and only its selected models. The benchmark’s conda environments and CLI remain independent.

Authored scenario specifications remain in `studio/scenarios/`. Preparation and training write runtime manifests and evidence under ignored `studio/artifacts/`, so routine operation does not modify source specifications. Relevant source drift invalidates execution/replay; UI-only commits do not change benchmark content identity. See [integration](../integration/tembed/README.md) and [migration](migration.md).

## Accessibility as a system requirement

Keep explanations contextual and optional. Use readable tables before plots, visible focus, keyboard controls, labeled state, captions, and text alongside color. Every visualization has a textual takeaway and a statement of its limits. Two-dimensional embeddings are optional projections and cannot be the sole evidence for distance or correctness. Each primer links to a scenario's introductory path and its expert investigation. Each scenario links back to just the relevant primer, without a mandatory tutorial.
