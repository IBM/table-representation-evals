# Contributing

Start with [installation](docs/installation.md), [architecture](docs/architecture.md), and the [integration boundary](integration/tembed/README.md). Studio contributions use the repository's [Apache 2.0 license](../LICENSE). Reuse repository-wide licenses and policies; keep only extension-specific setup, configuration, and guidance under `studio/`. Preserve third-party notices and record provenance for new sources. Keep checkpoints, datasets, credentials, fitted models, and local histories out of Git.

## Develop and check

Run these commands from `studio/` in the TEmBed checkout:

```sh
python3 scripts/studio.py setup
python3 scripts/studio.py check
npm test --prefix ui
npm run build --prefix ui
```

These checks need installed packages and a verified enclosing source tree, but no model/data downloads. Real-artifact tests skip when assets are absent. To validate actual scenarios, prepare data/models and run `check --models`; add `--structural` after preparing TARTE.

For live UI development, run `npm run dev --prefix ui` beside the API and visit port 5173. Its proxy targets API port 8000. Restart the API after Python changes; the launcher does not enable automatic reload.

Add focused regression checks for changes to behavior, provenance, labels, worker lifecycle, or replay. Synthetic fixtures remain separate from research evidence. For UI changes check keyboard interaction, narrow layouts, loading/error/unavailable states, and the beginner path. See [validation](docs/validation.md) for broader checks.

## Dependency changes

Edit the appropriate `.in` file and regenerate only its lock with Python 3.12:

```sh
uv --cache-dir artifacts/cache/uv pip compile --python 3.12 requirements.in --generate-hashes --output-file requirements.lock
uv --cache-dir artifacts/cache/uv pip compile --python 3.12 requirements-structural.in --generate-hashes --output-file requirements-structural.lock
```

Review changed versions/hashes and reinstall in a fresh environment. Frontend dependency changes update both `ui/package.json` and `ui/package-lock.json`; routine installs use `npm ci`. Keep the main, TARTE and optional generation environments separate.

Keep dataset acquisition URLs and checksums in `studio_data/sources.lock.json`; scenario specifications refer to them through `preparation.source_ids`. Avoid copying source descriptors or shared benchmark implementations into the extension.

See [catalog and experiment contracts](docs/catalog.md) to add a scenario using an existing task and dataset, register private metadata, or prepare only selected datasets. New task implementations remain reviewed source changes; catalog metadata cannot select arbitrary executable code.

See [benchmark export and portable experiments](docs/benchmark-bridge.md) for the reviewed upstream mappings, aggregate-result provenance limits, and fresh-process reproduction contract. Add a conformance check against the real upstream configuration builder when extending an export mapping.

See [controlled examples](docs/generated-examples.md) for the optional Mimesis environment, generation contract, complete identity oracle and partitioned candidate protocol. Regenerate `requirements-generation.lock` from its `.in` file with Python 3.12 when changing that optional dependency. Run `python -m unittest tests.test_generation -v` with the optional environment installed to include actual deterministic generation and fresh-process portable reproduction checks; lifecycle/bounds checks also run without it.

Shared benchmark changes and Studio adaptations belong in the same PR. Update serializers, metrics, model adapters, or source contracts with focused conformance checks and run the affected benchmark checks. `benchmark-source.json` describes the source boundary; do not write the current commit into a self-referential source pin. For deliberate sibling-checkout experiments:

```sh
TEMBED_BENCHMARK_ROOT=/path/to/table-representation-evals python3 -m integration.tembed.source --development
```

For running against uncommitted benchmark edits, add `--development` to the launcher action, or set `TEMBED_DEVELOPMENT=1`. Development provenance records the actual commit, source hash, and scoped dirty state. Release evidence should use a clean reviewed source revision. Document output-affecting changes and regenerate relevant evidence. Keep generated preparation/evaluation manifests in ignored `artifacts/`; authored scenario specifications stay under `scenarios/`. See [migration](docs/migration.md) before working with historical standalone traces.

Use TEmBed's [issues](https://github.com/IBM/table-representation-evals/issues) and pull requests for Studio contributions. Describe the concrete problem, resulting behavior, verification, and changed research claims. Keep PR drafts, local validation logs, screenshots, and research production material out of source commits. See [security reporting](docs/security.md) for sensitive findings and [validation](docs/validation.md) for checks before contributing.

The repository's Developer Certificate of Origin check requires a `Signed-off-by` trailer on each commit. After confirming the certificate, use `git commit -s` with your contributor identity.
