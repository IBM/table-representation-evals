# TEmBed Studio

**Does the representation preserve what your data task needs?**

An optional interactive extension of [TEmBed](../README.md), providing a local research workbench for finding data, matching products, and predicting values. Three scenarios share a guided UI, optional primers, actual model-input inspection, controlled transformations, measured recipe selection, and replayable evidence. Runs use authentic data and pinned public checkpoints. The synthetic learning lab is clearly separate from research measurements.

![TEmBed Studio: three task entry points and a real experiment comparing original and changed table records](docs/images/workspace.png)

The shared workspace connects a controlled change to an observed consequence. Optional guidance and technical evidence stay with the same experiment.

## Get started

Use a **Git checkout of TEmBed** that includes this `studio/` directory. Studio setup is independent of the benchmark’s conda setup; it creates only Studio environments and frontend assets. The tested runtime is an Apple Silicon Mac with Python 3.12.12, uv 0.11.32, Node 26.5.0, and npm 11.17.0. See [requirements](docs/requirements.md) and [installation](docs/installation.md).

From the TEmBed repository root:

```sh
python3 studio/scripts/studio.py setup
python3 studio/scripts/studio.py prepare
python3 studio/scripts/studio.py run
```

Open **http://127.0.0.1:8000/**. Stop with Ctrl-C. Setup verifies the enclosing benchmark source, installs Studio’s locked dependencies, and builds the UI. Preparation downloads data/checkpoints and fits prediction pipelines; it requires network access. The standard installation runs all three scenarios. First model use can be slower while its worker loads; subsequent requests reuse that worker.

For the optional TARTE structural comparison, add `--structural` to both `setup` and `prepare`. TARTE requires an additional **7.24 GB FastText file** and an isolated environment. The full configuration was verified on a 64 GB Mac; allow at least 20 GB free disk space. Other hardware needs its own validation and latency calibration.

Follow the [Getting Started tour](docs/getting-started.md). Run `python3 studio/scripts/studio.py evaluate` to produce development calibrations, held-out reports, and measured-budget evidence; add `--structural` for the bounded TARTE study. Missing capabilities and measurements are reported explicitly.

```sh
python3 studio/scripts/studio.py check
# Once the full assets are prepared:
python3 studio/scripts/studio.py check --models --structural
python3 studio/scripts/studio.py prepare --offline --structural --skip-training
```

The first check downloads no models or data. Tests requiring unprepared real artifacts report skips. Offline preparation verifies existing assets; it cannot download missing ones. All core scenarios work offline after preparation. See [troubleshooting](docs/troubleshooting.md) for recovery steps.

Large data, checkpoints, indexes, fitted predictors, and run history stay in ignored `studio/artifacts/`. Source Git includes acquisition manifests/checksums, authored scenario definitions, primers, code, tests, and runtime documentation. Within `studio/`, acquisition identities live in `studio_data/sources.lock.json` and `manifests/*.json`; `scenarios/*/manifest.json` holds authored specifications. Preparation writes checksummed runtime manifests to `artifacts/data/prepared/<scenario>/manifest.json` without changing those specifications. The exact TabArena fold was recovered after the original endpoint failed; see [data provenance](docs/data-provenance.md).

## Explore the three stories

| Scenario | Introductory interaction | Expert investigation |
| --- | --- | --- |
| Find the right data | Search real BIRD data; see why moving values changes relationships | Inspect table→column→value stages, input truncation, candidate scope, exact relation checks, TARTE and semantic comparisons, and a read-only count witness |
| Match the same product | Compare two real catalog listings and their attributes | Inspect original match/nonmatch/unknown annotations, self-exclusion, source restrictions, rankings, and lexical/semantic controls |
| Predict a value | Compare predictions with a held-out diamond's observed price | Inspect train/development/test isolation, raw-XGBoost versus MiniLM-XGBoost versus native TabDPT, aggregate error, and edited-input predictions with unknown truth |

**Guide me**, **Explain this**, and **Inspect evidence** refer to the same experiment. The [primer lab](docs/primers/lab.html) teaches representations, relationships, identity, and prediction offline; opening it preserves the live experiment. [Scenario briefs](scenarios/README.md) contain introductory and expert paths.

## Documentation and validation

- [Getting Started](docs/getting-started.md): an accessible tour of all three scenarios.
- [Demo runbook](docs/demo-runbook.md): launch, five-minute tour, free exploration, replay, and recovery.
- [Validation](docs/validation.md): verified behavior, measured scope, and limitations.
- [Architecture](docs/architecture.md), [data provenance](docs/data-provenance.md), and [research background](docs/research-provenance.md).

The measured corpus contains 19 BIRD tables across three domains, 4,589 Amazon–Google product records, and a diamonds slice with 2,048 training, 256 development, and 512 test rows. These are Studio experiments, not full benchmark reruns. Similarity is not identity probability; exact equality and a model's structural triplet margin answer different questions; native TabDPT predictions are not embedding-quality measurements. No user-study results are claimed.

## Benchmark integration

Studio uses the benchmark source in the enclosing TEmBed checkout. [benchmark-source.json](benchmark-source.json) declares the source boundary and adapter version; each run records the repository revision, relevant source hashes, and scoped dirty state. Bootstrap validates this layout without fetching or modifying source. Studio calls the shared serializers, reference metrics, TARTE adapter, and TabDPT interface through its integration/worker boundary. [Integration notes](integration/tembed/README.md) explain verification and replay.

For changes to shared benchmark code, use explicit development mode:

```sh
python3 studio/scripts/studio.py run --development
```

From `studio/`, an optional sibling-checkout inspection is:

```sh
TEMBED_BENCHMARK_ROOT=/path/to/table-representation-evals python3 -m integration.tembed.source --development
```

Development provenance records the actual commit, content identity, and dirty state. Released evidence should use a clean reviewed revision. UI-only commits do not change the benchmark’s content identity; relevant source or recipe changes require fresh evidence. Heavy-model workers can be added behind the capability registry; HyTrel/GritLM are not claimed as installed. `TEMBED_PYTHON` and `TEMBED_STRUCTURAL_PYTHON` can select equivalent isolated interpreters for verification.

Paths below are relative to `studio/`:

| Path | Responsibility |
| --- | --- |
| `ui/`, `api/` | React/TypeScript workspace, validated API, async jobs, planner, persisted traces |
| `workers/`, `integration/tembed/` | Isolated model processes and verified benchmark boundary |
| `studio_data/`, `scenarios/`, `manifests/` | Acquisition, serving/label separation, authored specifications and source/model identities |
| `scripts/`, `tests/` | Setup, fitting, checks, and conformance tests |
| `docs/`, `docs/primers/` | Installation, operation, provenance, and teaching |
| `../benchmark_src/`, `../approaches/`, `../configs/` | Shared benchmark implementation and configuration |

## Development and license

From `studio/`, run `npm run dev --prefix ui` for frontend development beside the API; Vite serves port 5173 and proxies API requests to port 8000. See [Contributing](CONTRIBUTING.md), [local deployment and security](docs/security.md), and [validation](docs/validation.md). The default local installation needs no credentials or `.env` file.

Studio is covered by the repository's [Apache 2.0 license](../LICENSE). Third-party software, checkpoints, and datasets retain their own terms; see [third-party attribution](THIRD_PARTY_NOTICES.md). Apache 2.0 does not relicense downloaded data or pretrained vectors.
