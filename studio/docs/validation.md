# Validation and interpretation

Validate the installed source, prepared assets, and actual model behavior separately. Passing source tests does not establish model quality or reproduce the full TEmBed benchmark.

## Source and frontend checks

From the TEmBed repository root, after [setup](installation.md):

```sh
python3 studio/scripts/studio.py check
npm test --prefix studio/ui
npm run build --prefix studio/ui
```

The source suite covers API behavior, registry/task contracts, use-case planning, immutable record/numeric intake, serving/label separation, source resolution, comparison denominators, portable reproduction, prediction identities, generation bounds, cancellation and worker lifecycle. Frontend helper tests cover scenario dispatch, reviewed-preview invalidation, import mappings, numeric precision, selected-record restoration, comparison state and constructed-data evidence. Tests requiring real data or fitted models explicitly skip when those assets are absent; inspect the reported skips. These commands do not download models or data.

The [Studio CI workflow](../../.github/workflows/studio.yml) installs the main and optional hash-locked generation environments, runs source and frontend helper tests, and builds the UI on macOS without prepared real-data/model assets. Generator checks can run without a model checkpoint; real-artifact skips remain explicit. Its result applies to the checked commit and runner, not every supported model or deployment.

## Prepared data and real models

After preparation, run:

```sh
python3 studio/scripts/studio.py prepare --offline --skip-training
python3 studio/scripts/studio.py check --models
studio/.venv/bin/python studio/scripts/verify_prediction_evidence.py
studio/.venv/bin/python studio/scripts/verify_prediction_replay.py
# For a separately fitted Airfoil package:
studio/.venv/bin/python studio/scripts/verify_prediction_evidence.py --dataset airfoil-self-noise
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

The production smoke test begins at the use-case catalog, enters the shared benchmark workspace and uses real analytics, record-retrieval and prediction results. It covers inputs, export/replay, target reveal, edits, history, keyboard navigation, responsive widths and reduced motion. The primer check also verifies offline operation without external requests. See [UI testing](../ui/README.md) for additional checks. Generated reports and screenshots are local ignored artifacts; include only relevant findings in a contribution.

Changes to planning, intake, comparisons or transfers also need their affected workflow checked in the browser: save and resume a draft, bind and save a custom scenario, invalidate a preview after edits, recover from an invalid import, inspect a completed/failed comparison case, and reproduce an included-data bundle. For generation changes, check optional-environment absence, preview/publication, origin labels, paired exclusions and label invalidation. The original smoke tour alone does not cover these newer flows.

## Controlled generation

Install the optional environment with `python3 studio/scripts/studio.py setup --generation`, then run `.venv/bin/python -m unittest discover -s tests -p test_generation.py -v` from `studio/`. Run the full source suite for the associated robustness, planning and portability checks. The generation tests verify deterministic bytes, declared oracle truth, identity-disjoint partitions, immutable publication, label invalidation, bounded subprocesses and included-data reproduction. See [controlled examples](generated-examples.md) for the template's semantic limits.

## Scientific scope

Curated packages include 19 BIRD tables across three domains, 4,589 Amazon–Google product records, 4,910 DBLP–ACM bibliographic records, a diamonds slice with 2,048 fitting/256 development/512 test rows, and 1,503 Airfoil measurements under a declared grouped split. Imported and constructed packages declare their own protocols. Run `python3 studio/scripts/studio.py evaluate` for the original bounded calibration/evaluation workflows, and use the comparison workbench for selected registered datasets; add `--structural` to evaluation for TARTE. Inspect recorded source, model, data, split and timing identities before comparing results.

Catalog annotations are incomplete and pair splits are not entity-disjoint. BIRD annotations cover subsets of fields, and a single discovered table can omit required fields. Token truncation and very small structural margins can affect interpretation. Warm selection costs exclude cold initialization, indexing, and HTTP overhead. Native TabDPT measures a prediction pipeline, not extracted embedding quality.

CSV publication is not evidence of model suitability. A compatible task or available model is a starting comparison, not a measured recommendation. Constructed identity labels cannot score a substitute-finding goal, and controlled examples do not establish realism, privacy or transfer to a real population. Failed or unscored comparison cells remain visible; their omission from completed-case means does not establish a winner.

These checks do not certify all browsers or platforms, accessibility conformance, beginner comprehension, a human usability study, or benchmark-wide rankings. See [requirements](requirements.md), [data provenance](data-provenance.md), and [artifact compatibility](migration.md).
