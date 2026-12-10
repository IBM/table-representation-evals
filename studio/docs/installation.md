# Installation

Start with the [requirements](requirements.md). Install [Git](https://git-scm.com/downloads), [Python 3.12](https://www.python.org/downloads/), [uv](https://docs.astral.sh/uv/getting-started/installation/), and [Node/npm](https://nodejs.org/en/download). Use the tested versions for the closest reproduction.

On macOS, XGBoost also needs the OpenMP system library. Install it with [Homebrew](https://brew.sh/) before running the source checks or fitting predictors:

```sh
brew install libomp
```

This system dependency is separate from the locked Python environments. The macOS CI job installs it explicitly.

Studio is an optional extension in the TEmBed source tree. Use a **Git checkout** with the `studio/` directory; Git metadata is required for source provenance. A host-generated source ZIP is not a supported installation. From a new clone:

```sh
git clone https://github.com/IBM/table-representation-evals.git
cd table-representation-evals
```

All launcher commands below run from that repository root. The equivalent `python3 scripts/studio.py ...` commands work after `cd studio`. You do not need to run `setup_benchmark.sh` or install all benchmark approaches to use Studio. The benchmark’s existing conda workflow remains independent.

## Standard installation and prepared examples

```sh
python3 studio/scripts/studio.py setup
python3 studio/scripts/studio.py prepare
python3 studio/scripts/studio.py run
```

Open <http://127.0.0.1:8000/>. The launcher serves the production UI and API on localhost. Stop with Ctrl-C.

`setup` verifies the enclosing benchmark source, creates `studio/.venv`, installs `studio/requirements.lock` with hash checking, and runs `npm ci` and the UI build. It does not initialize benchmark submodules or modify benchmark source. `prepare` acquires the five curated data packages, MiniLM/E5/Granite and TabDPT, then fits the three original diamonds prediction pipelines. Exact and TF-IDF controls need no checkpoints. TARTE is explicitly unavailable in this configuration. Airfoil data can be browsed but needs its own [fitting step](regression-data.md) before prediction.

To prepare only selected data without acquiring unrelated models, use `python3 studio/scripts/studio.py prepare --dataset dblp-acm`; repeat `--dataset` for multiple packages. Imported and generated data are published through their own validated workflows, not re-created by default preparation. The use-case catalog distinguishes data, task and model readiness.

After the first tour, compute calibration and held-out reports:

```sh
python3 studio/scripts/studio.py evaluate
python3 studio/scripts/studio.py check --models
```

Budget recommendations need these local measurements. Another machine’s report does not establish local latency.

## Optional TARTE structural comparison

```sh
python3 studio/scripts/studio.py setup --structural
python3 studio/scripts/studio.py prepare --structural
python3 studio/scripts/studio.py evaluate --structural
python3 studio/scripts/studio.py check --models --structural
python3 studio/scripts/studio.py run
```

This adds `studio/.venv-structural`, TARTE’s checkpoint, and its **7.24 GB** FastText binary. It can be added to a standard installation. TARTE compares table representations; it is not a natural-language query encoder. See [workers](../workers/README.md).

## Offline demonstration

For optional constructed record examples, run `python3 studio/scripts/studio.py setup --generation`. This adds the small isolated `.venv-generation` environment; it does not install a generator into the model environment. See [controlled examples](generated-examples.md) for its bounds, labels and local-only execution.

Complete setup, preparation, fitting, and required evaluation online. Then verify existing assets without refitting:

```sh
python3 studio/scripts/studio.py prepare --offline --skip-training
python3 studio/scripts/studio.py check --models
python3 studio/scripts/studio.py run
```

Add `--structural` to the first two commands when TARTE is included. Offline preparation fails if assets are missing or invalid; it cannot download replacements. Rehearse the [tour](getting-started.md) with networking disabled on the target machine. The standalone primer also works offline.

## Local files and source verification

Source Git contains authored scenario specifications, acquisition/model locks, primers, code, tests, and documentation. Within `studio/`, generated data, local registry entries, plan drafts and results live in ignored `artifacts/`; environments live in `.venv`, `.venv-structural` and optional `.venv-generation`; frontend packages/builds live under `ui/node_modules` and `ui/dist`. Preparation writes runtime manifests to `artifacts/data/prepared/<dataset>/manifest.json`. It does not rewrite `scenarios/*/manifest.json`.

The source resolver reads `studio/benchmark-source.json` and verifies the enclosing TEmBed checkout. It records the actual repository revision plus a content hash and dirty state scoped to benchmark source. A changed relevant source file must be reviewed and committed before release execution, or used explicitly in development mode:

```sh
python3 studio/scripts/studio.py run --development
```

`TEMBED_DEVELOPMENT=1` is the corresponding environment setting. See [integration](../integration/tembed/README.md) for source overrides and replay compatibility.

The model resolver can also find pinned models in an existing Hugging Face cache. Those files do not become part of the checkout. Verify availability on the machine used for the demo. See [attribution](../THIRD_PARTY_NOTICES.md) for separate data/model terms.

The launcher does not read `.env`. Advanced interpreter overrides are `TEMBED_PYTHON`, `TEMBED_STRUCTURAL_PYTHON` and `TEMBED_GENERATION_PYTHON`; use equivalent isolated environments with the same locks. The supported instructions keep the default artifact layout. See [troubleshooting](troubleshooting.md) and [Contributing](../CONTRIBUTING.md) for recovery and dependency changes.
