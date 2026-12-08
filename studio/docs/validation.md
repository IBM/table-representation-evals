# Validation and interpretation

Validate the installed source, prepared assets, and actual model behavior separately. Passing source tests does not establish model quality or reproduce the full TEmBed benchmark.

## Source and frontend checks

From the TEmBed repository root, after [setup](installation.md):

```sh
python3 studio/scripts/studio.py check
npm run build --prefix studio/ui
```

The source suite covers API behavior, serving/label separation, transformations, source resolution, generated-manifest integrity, cache/replay compatibility, prediction identities, evaluation denominators, cancellation, and worker lifecycle. Tests requiring real data or fitted models explicitly skip when those assets are absent; inspect the reported skips. These commands do not download models or data.

The [Studio CI workflow](../../.github/workflows/studio.yml) runs source tests and the frontend build on macOS without prepared scenario assets. Its result applies to the checked commit and runner, not every supported model or deployment.

## Prepared data and real models

After preparation, run:

```sh
python3 studio/scripts/studio.py prepare --offline --skip-training
python3 studio/scripts/studio.py check --models
studio/.venv/bin/python studio/scripts/verify_prediction_evidence.py
studio/.venv/bin/python studio/scripts/verify_prediction_replay.py
```

For a prepared TARTE installation, add `--structural` to the first two commands. Offline preparation checks existing assets and fails if they are missing or invalid. Model checks exercise actual encoder outputs, repeatability, native prediction, and TARTE's row-order control. Their synthetic inputs are smoke tests, not performance measurements.

Prediction verification recomputes development/test metrics and checks source targets, splits, and fitted-artifact identities. Replay samples saved-batch versus live-single predictions within $0.01 and identical repeated predictions within $0.001. Edited inputs have unknown observed targets. These sampled checks do not establish equivalence for every possible input.

## Browser checks

With Playwright and Chromium installed in the Python environment used for browser testing:

```sh
python3 studio/tests/check_primer_browser.py
# In another terminal, start the prepared application:
python3 studio/scripts/studio.py run
# Then test the running application:
python3 studio/ui/tests/browser_smoke.py
```

The production smoke test uses real scenario/model results and covers inputs, export/replay, target reveal, edits, history, keyboard navigation, responsive widths, and reduced motion. The primer check also verifies offline operation without external requests. See [UI testing](../ui/README.md) for additional checks. Generated reports and screenshots are local ignored artifacts; include only relevant findings in a contribution.

## Scientific scope

Studio uses bounded scenarios: 19 BIRD tables across three domains, 4,589 Amazon–Google product records, and a diamonds slice with 2,048 fitting, 256 development, and 512 test rows. Run `python3 studio/scripts/studio.py evaluate` to measure your installation; add `--structural` for TARTE. Inspect recorded source, model, data, split, and timing identities before comparing results.

Catalog annotations are incomplete and pair splits are not entity-disjoint. BIRD annotations cover subsets of fields, and a single discovered table can omit required fields. Token truncation and very small structural margins can affect interpretation. Warm selection costs exclude cold initialization, indexing, and HTTP overhead. Native TabDPT measures a prediction pipeline, not extracted embedding quality.

These checks do not certify all browsers or platforms, accessibility conformance, beginner comprehension, a human usability study, or benchmark-wide rankings. See [requirements](requirements.md), [data provenance](data-provenance.md), and [artifact compatibility](migration.md).
