# TEmBed Studio

New to the project? Open **Meet TEmBed · 5-minute tour** in Studio, or read [how the library and Studio work together](docs/introduction.md). The interactive introduction includes an essentials path, a full story, and a starter benchmark configuration.


**Find the right method for your table data.**

An optional interactive extension of [TEmBed](../README.md), providing a local research workbench for finding data, reconciling records, and predicting numeric values. Start with a use case, review the proposed task and evidence, then explore a case or compare a bounded suite. A shared registry supports prepared examples, imported datasets, and reusable scenarios. Runs retain actual model inputs, source identities, and replayable evidence. The synthetic learning lab is clearly separate from research measurements.

Studio helps you compare methods on the same inputs, inspect what they miss, and keep experiments you can repeat. Start with the flight example: a table-discovery task supplies the search scope for column and value retrieval, using a different method at each representation level. Matching and prediction examples compare alternatives within one task. The [first-visit guide](docs/getting-started.md#four-terms-to-keep-separate) explains tasks, representations, methods, and connected workflows.

![TEmBed Studio: three task entry points and a real experiment comparing original and changed table records](docs/images/workspace.png)

The shared workspace connects a controlled change to an observed consequence. Optional guidance and technical evidence stay with the same experiment.

For a public site without an inference server, see the [static GitHub Pages edition](docs/static-deployment.md). It preserves saved results, complete comparisons, source inspection, and downloadable evidence with explicit precomputed labels.

## Get started

Use a **Git checkout of TEmBed** that includes this `studio/` directory. Studio setup is independent of the benchmark’s conda setup; it creates only Studio environments and frontend assets. The tested runtime is an Apple Silicon Mac with Python 3.12.12, uv 0.11.32, Node 26.5.0, and npm 11.17.0. See [requirements](docs/requirements.md) and [installation](docs/installation.md).

From the TEmBed repository root:

```sh
python3 studio/scripts/studio.py setup
python3 studio/scripts/studio.py prepare
python3 studio/scripts/studio.py run
```

Open **http://127.0.0.1:8000/**. Stop with Ctrl-C. Setup verifies the enclosing benchmark source, installs Studio’s locked dependencies, and builds the UI. Preparation downloads data/checkpoints and fits the original prediction pipelines; it requires network access. Data packages can also be prepared individually with `prepare --dataset <id>`. Airfoil and imported numeric datasets require their own [dataset-specific fitting](docs/regression-data.md). First model use can be slower while its worker loads; subsequent requests reuse that worker.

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

## Start with your task

The use-case catalog and [five-step planner](docs/planning.md) distinguish identity, similarity, structural preservation, and numeric prediction. A saved plan records assumptions, labels, constraints, and the proposed task. Missing judgments lead to exploration with quality claims withheld. The direct benchmark entrance opens the same execution workspace.

- [Import two record sources](docs/data-import.md), map identifiers and fields, and review optional judgments/splits before publication.
- [Compare a bounded suite](docs/comparisons.md) across recipes and variants, retaining every planned outcome and its denominator.
- [Continue in TEmBed or reproduce an export](docs/benchmark-bridge.md) using supported upstream configurations and portable run bundles.
- [Prepare numeric regression data](docs/regression-data.md) with explicit targets, units, features, and split rules.
- [Create a controlled example](docs/generated-examples.md) and compare one-factor changes with declared synthetic truth and visible exclusions.

## Explore the task families

| Scenario | Introductory interaction | Expert investigation |
| --- | --- | --- |
| Find the right data | Search real BIRD data; see why moving values changes relationships | Inspect table→column→value stages, input truncation, candidate scope, exact relation checks, TARTE and semantic comparisons, and a read-only count witness |
| Find corresponding records | Compare product or bibliographic records, or import two CSV sources | Inspect match/nonmatch/unknown judgments, source restrictions, shared-case comparisons, and lexical/semantic controls |
| Predict a value | Predict held-out diamond prices or Airfoil sound pressure | Inspect train/development/test isolation, dataset-specific pipelines and units, aggregate error, and edited-input predictions with unknown truth |

**Guide me**, **Explain this**, and **Inspect evidence** refer to the same experiment. The [primer lab](docs/primers/lab.html) teaches representations, relationships, identity, and prediction offline; opening it preserves the live experiment. [Scenario briefs](scenarios/README.md) contain introductory and expert paths.

## Documentation and validation

- [Getting Started](docs/getting-started.md): use-case planning, prepared examples, imports, and shared task families.
- [Demo runbook](docs/demo-runbook.md): launch, five-minute tour, free exploration, replay, and recovery.
- [Validation](docs/validation.md): verified behavior, measured scope, and limitations.
- [Architecture](docs/architecture.md), [data provenance](docs/data-provenance.md), and [research background](docs/research-provenance.md).

Prepared examples include 19 BIRD tables across three domains, 4,589 Amazon–Google product records, 4,910 DBLP–ACM bibliographic records, the original diamonds slice, and 1,503 Airfoil measurements. These are declared Studio protocols, not full benchmark reruns. Similarity is not identity probability; sparse judgments do not make unknown pairs negative; exact equality and a structural triplet margin answer different questions. Native TabDPT predictions are not embedding-quality measurements. Model availability and fitted artifacts are specific to each dataset. No human usability or adoption result is claimed.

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
