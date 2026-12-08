# Architecture and ownership

Studio presents one experiment at three depths: task outcome, optional explanation, and technical evidence. Opening a primer or evidence drawer must preserve the selected scenario, record, transformation, and run. Visitors can enter through any scenario or start with the [primer collection](primers/README.md).

```mermaid
flowchart LR
  Primer[Primer docs and learning lab] <--> UI[Shared table workspace]
  UI --> API[Session and operation API]
  API --> Registry[Capabilities and recipe registry]
  API --> Engine[Task execution and selection]
  Engine --> Adapter[Studio integration adapter]
  Adapter --> Workers[Isolated persistent workers]
  Workers --> Benchmark[Shared TEmBed source]
  Engine --> Store[Versioned data and indexes]
  Engine --> Trace[Evidence and replay records]
  API --> Variant[Controlled transformations]
  Variant --> Trace
  Packages[Three scenario packages] --> Registry
  Packages --> Store
```

This architecture is implemented locally. React/TypeScript serves the shared workspace; FastAPI validates and schedules jobs; SQLite persists traces; verified NPZ/JSON stores candidate indexes; spawned model workers isolate native libraries and incompatible dependencies. Studio lives under `studio/` in the same Git checkout as the benchmark, with an explicit source adapter and independent installation. See the [API contract](../api/contract.md), [worker boundary](../workers/README.md), and [validation](validation.md).

## Shared contracts

| Contract | Required information |
| --- | --- |
| Object reference | Dataset/version, database/table, representation level, stable row/column/value IDs, source coordinates |
| Recipe | Code/checkpoint revision, input serialization, level, query mode, normalization, frozen sample IDs, token limits, preprocessing, supported operations, device |
| Run trace | Actual inputs, candidates, ranked IDs and scores or predictions, transforms and seeds, label provenance, per-phase costs, failures, execution state, content hashes |
| Scenario package | Introductory/expert paths, task contracts, data and label manifests, deterministic interactions, outcome renderer, validation checks |
| Prediction artifact | Immutable train/dev/test IDs, target exclusion, fitted preprocessing, model artifact hash, seed, training recipe, held-out predictions |

The implemented trace schema is version 1.1. Scenario loaders supply columns, source coordinates, target metadata, and examples; shared API validation operates on those contracts. Bounded scenario-specific preparation and prediction fitting live in `studio_data/`, separate from generic execution.

## Execution boundary

The frontend calls a small Python API. Workers load only compatible model dependencies, remain warm, and return complete traceable outputs. Training and corpus/index preparation run offline; interactive requests perform bounded encoding, search, inference, or controlled comparison. Start with auditable exact vector search for the bounded corpus and verify agreement with the upstream reference ranking.

Gold labels are read by evaluation, never by serving-index construction. A prediction target is hidden from inference even if the UI reveals it later for scoring. Cached results require matching input/data/recipe identities. The UI labels computed, cached, and published-reference results separately; primer examples carry a fourth, explicit **synthetic illustration** label.

## Component ownership

- Benchmark: encoders, dataset preparation, task definitions, reference metrics and runners, reusable correctness fixes.
- Studio: teaching, scenario packages, UI/API, worker wrappers, selection policy, interactive traces, deployment, and application checks.
- Artifact storage: downloaded data, weights, indexes, fitted predictors, and run bundles, addressed by version and hash.

The enclosing source checkout preserves the benchmark’s path-based loading and configuration discovery. `benchmark-source.json` declares the boundary; each run records the combined repository revision and separate benchmark/Studio content identities. The frontend never imports upstream Python, and the API does not accumulate model-specific imports. Studio setup uses its own dependency locks and only its selected models. The benchmark’s conda environments and CLI remain independent.

Authored scenario specifications remain in `studio/scenarios/`. Preparation and training write runtime manifests and evidence under ignored `studio/artifacts/`, so routine operation does not modify source specifications. Relevant source drift invalidates execution/replay; UI-only commits do not change benchmark content identity. See [integration](../integration/tembed/README.md) and [migration](migration.md).

## Accessibility as a system requirement

Keep explanations contextual and optional. Use readable tables before plots, visible focus, keyboard controls, labeled state, captions, and text alongside color. Every visualization has a textual takeaway and a statement of its limits. Two-dimensional embeddings are optional projections and cannot be the sole evidence for distance or correctness. Each primer links to a scenario's introductory path and its expert investigation. Each scenario links back to just the relevant primer, without a mandatory tutorial.
