# Requirements

The reference deployment is an Apple Silicon Mac using CPU workers. The full demonstration has been exercised with **64 GB memory**, Python **3.12.12**, uv **0.11.32**, Node **26.5.0**, and npm **11.17.0**. These are tested versions, not a claim that every older or newer version works. `.python-version` and `.node-version` record the tested language runtimes.

| Requirement | Purpose |
| --- | --- |
| Git and a TEmBed Git checkout including `studio/` | Verify the enclosing benchmark source and record provenance |
| Python 3.12 | API, acquisition, evaluation, and workers |
| uv | Install isolated, hash-locked Python environments |
| Node/npm | Install and build the React/TypeScript UI |
| macOS OpenMP runtime (`brew install libomp`) | Load XGBoost for source checks and prediction fitting |
| Modern browser | Run the UI and standalone visual primer lab |
| Network during setup/preparation | Fetch packages, data, and checkpoints |

The installed Vite package declares Node `^20.19.0 || >=22.12.0`; Studio has been verified with Node 26.5.0. Runtime serving does not require a Node process after the UI is built.

## Storage and memory

The standard installation downloads MiniLM, E5, Granite, native TabDPT, and scenario data. Checkpoint weights total approximately 1.1 GB before environments, caches, indexes, and fitted predictors. Reserve several additional gigabytes for those generated files. This smaller path still performs real inference and training.

Optional TARTE adds a 7,237,176,312-byte FastText binary and a 101,856,962-byte checkpoint, plus another environment. Reserve **at least 20 GB free space** for the full installation. A small-memory laptop may be unsuitable; no minimum RAM below the tested 64 GB configuration has been established. Downloading, fitting, calibration, and initial model loading take time. Latency must be measured on the target machine.

No GPU, paid API, API key, or cloud account is required. Linux, Windows, Intel Mac, GPU, and remote-worker deployments are not qualified release targets. The macOS CI workflow checks the supported runtime without model downloads; it does not certify a full offline deployment on every runner.

## Dependency boundaries

- `requirements.in` and `requirements.lock`: direct dependencies and full hashed main-runtime resolution.
- `requirements-structural.in` and `requirements-structural.lock`: isolated TARTE runtime, including its NumPy 1.x boundary.
- `requirements-generation.in` and `requirements-generation.lock`: optional isolated Mimesis runtime for bounded controlled examples; no neural checkpoint or remote provider is needed.
- `ui/package-lock.json`: frontend resolution; install with `npm ci`.
- `benchmark-source.json`: enclosing source boundary and adapter version; actual Git revision and scoped source hashes are recorded per run.
- `manifests/*.json` and `studio_data/sources.lock.json`: model/data revisions, hashes, and terms references.

These paths are relative to `studio/`. The benchmark’s root conda setup and dependencies remain independent; Studio is not installed by the benchmark workflow. Do not combine the Python environments or add global site packages. Package installation needs network access unless packages are cached. Offline operation begins **after** preparation and verification.

The catalog and plan builder can record an incomplete use case before its data or models are ready. Record CSV intake and controlled generation publish local datasets without training a new model. Numeric imports require dataset-specific fitting before prediction; Airfoil and imported packages cannot reuse the diamonds fitted models. See [numeric datasets](regression-data.md) and [controlled examples](generated-examples.md).
