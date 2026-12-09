# Numeric prediction datasets

Studio's regression task compares fixed raw-feature XGBoost and MiniLM–XGBoost pipelines on separately prepared datasets. Availability, model files, target names, units, splits, and measured evidence belong to the selected dataset. A fitted diamonds recipe does not make the same recipe ready for another dataset.

The existing diamonds package preserves its source values and published bounded split of 2,048 training, 256 development, and 512 test rows. It also supports the previously implemented native TabDPT pipeline. Airfoil uses the shared training/inference path with five numeric inputs and a sound-pressure target in dB; native TabDPT is not claimed as fitted or supported for that package.

## Prepare, fit, verify

Prepare a single acquired package without downloading model environments:

```sh
python3 scripts/studio.py prepare --dataset airfoil-self-noise
```

Add `--offline` when the pinned data archive is already cached. Fit and verify the selected dataset in the Studio environment:

```sh
.venv/bin/python scripts/train_prediction.py --dataset airfoil-self-noise --recipes raw-xgb minilm-xgb
.venv/bin/python scripts/verify_prediction_evidence.py --dataset airfoil-self-noise
```

The pinned MiniLM checkpoint and its environment must be available for the embedding recipe. Training uses the same declared XGBoost configuration for both representations; preprocessing fits only on training rows. Recorded development measurements support selection, and held-out test results remain separate. Encoding, fitting, batch prediction, and single-record request timings have distinct meanings.

Fitted manifest schema 3 binds dataset/version, target/unit, ordered feature schema, stable row IDs, split, source/preparation identity, fitting implementation/environment, and model/encoder identities. Historical schema 2 fitted evidence is not upgraded. To intentionally refit under a changed contract, use `--archive-existing`; this preserves the previous model directory under the package's local `model-history/` before fitting new models. Keep the historical checkout and evidence needed to reproduce old results.

## Import numeric CSV data

Use a UTF-8 CSV with a unique source ID, one finite numeric target per row, and one to 32 explicitly mapped numeric features. The initial intake supports 30 to 10,000 rows. Source files are bounded to 5,000,000 bytes, 128 columns, and 4,096 characters per cell. Missing feature values can remain empty; the raw-feature pipeline fits imputation on training data, while the embedding pipeline uses a consistent missing-value representation in batch and single-row text. Target values cannot be missing or infinite. Every feature needs at least one observed training value, and training targets need variation.

Parsed floating-point feature values retain their precision through serving and model-input serialization. Source-value displays preserve their numeric text, including scientific notation for tiny values; result metrics use their separately declared display precision. This preserves the parsed binary floating-point value, not arbitrary decimal precision beyond that representation.

The source ID, target, and split columns cannot enter the feature representation. Supplied feature order is preserved. Stable serving IDs are `row:<source_id>`, scoped to the imported dataset. Source IDs must be unique, trimmed, nonempty, and at most 200 characters.

Create a JSON specification containing the source CSV text:

```json
{
  "schema_version": "1.0",
  "title": "Predict measured strength",
  "source": {
    "name": "Measurements",
    "filename": "measurements.csv",
    "csv_text": "sample_id,temperature_c,strength_mpa,split\n...",
    "id_column": "sample_id"
  },
  "features": [{"id": "temperature", "name": "Temperature", "column": "temperature_c"}],
  "target": {"column": "strength_mpa", "name": "Compressive strength", "unit": "MPa"},
  "split": {"method": "provided", "column": "split"}
}
```

The ellipsis marks where actual rows belong; this example is not valid input or benchmark evidence. Optional `dataset_id` follows the normal Studio identifier format. Otherwise the content and mappings determine an ID.

Choose a split explicitly:

- `provided`: map a column containing `train`, `valid`/`development`, and `test`/`evaluation`. Every split needs at least two rows. Optional `group_columns` assert that those groups stay disjoint; observed overlap is rejected.
- `group`: supply `group_columns` and an optional `seed` (default 42). At least ten distinct groups are required. Approximately 60/20/20 of groups become train/development/test; actual row and group counts are reported.
- `random`: provide an optional `seed` (default 42) for a 60/20/20 row split. This does not establish entity or setting separation.

Grouping can use measured setting features when explicitly declared. It cannot use the target. Missing grouping values are rejected. Target-based selection or hidden resplitting is not performed.

Preview and import with the CLI:

```sh
.venv/bin/python scripts/import_regression.py specification.json
.venv/bin/python scripts/import_regression.py specification.json --import
```

Import validates again, publishes the immutable local package, and returns the exact fitting command. It does not fit models automatically. `POST /api/datasets/regression/preview` accepts the same `RegressionImportSpec`; `POST /api/datasets/regression/import` takes `{spec, expected_fingerprint}`. The shared `POST /api/datasets/records/inspect` endpoint provides parsed headers and sample rows before mapping.

The package stores feature-only Parquet, targets, stable row IDs, split indices, separate serving/evaluation JSON, the submitted specification, and a checksum manifest. Serving exposes test feature rows. Development row IDs are available for evidence mapping, but interactive and batch prediction currently support held-out test rows only. Edited records have no observed outcome or per-record error. Imported packages remain local runtime state; source rights remain with their owners.

## Airfoil protocol and provenance

The [UCI Airfoil Self-Noise source](https://archive.ics.uci.edu/dataset/291/airfoil%2Bself-noise) provides frequency, angle of attack, chord length, free-stream velocity, displacement thickness, and scaled sound pressure. Studio treats all five inputs as numeric and records units in feature names. Its pinned ZIP has 60,126 bytes and SHA-256 `5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c`; the single member contains 1,503 finite rows with no exact duplicate full rows.

The declared group key is angle, chord, velocity, and displacement thickness; frequency varies within the group. There are 106 observed groups. Seed 42 assigns 63/21/22 groups, yielding 887/303/313 train/development/test rows. These settings are disjoint across splits. The protocol controls those declared groups, without asserting independence of every physical dependency. It is a Studio protocol, not the upstream OpenML/TabArena task 363612 split.

Retain the source's CC BY 4.0 attribution: Brooks, T., Pope, D., and Marcolini, M. (1989), *Airfoil Self-Noise*, UCI Machine Learning Repository, [DOI 10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C).
