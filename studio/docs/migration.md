# Artifact compatibility

Use a complete TEmBed Git checkout with Studio under `studio/`, and follow [installation](installation.md). Recreate environments from their locks when moving checkouts; copying virtual environments between paths is unsupported.

Runs record the repository revision plus separate content identities for benchmark source, Studio runtime code, and recipe specifications. Output-relevant changes invalidate replay, caches, or fitted artifacts. Changes confined to UI/documentation do not invalidate computational compatibility merely because the repository revision changed.

Current run traces use schema 1.2 and prepared-data manifests use schema 2. Saved schema 1.0/1.1 traces remain readable. Legacy traces without the benchmark source-hash contract are rejected for replay. Keep their original exports, source checkout, runtime, and assets to reproduce them; do not edit provenance fields to make an incompatible trace appear current.

Schema 1.2 records the selected task and dataset execution contracts independently of scenario titles and catalog membership. Scenario aliases can reuse a registered task and data package. New or renamed catalog cards do not change existing task evidence; changed selected task/data specifications invalidate dependent runs. Unknown historical scenario identifiers remain visible in saved history with a generic presentation.

Development calibration now requires an exact protocol identity, including representation level, cutoff, serialization, candidate scope, and explicit table binding. Older profiles without this identity remain historical artifacts and are not used as measured recommendations. Run a fresh development evaluation for the intended protocol. The registry migration also changes preparation validation: prepare selected packages from pinned sources with `python scripts/prepare_data.py --offline --dataset DATASET_ID`; refit prediction artifacts when their dependency checks require it.

After changing data preparation or model configuration, preserve existing evidence and regenerate preparation, fitted predictors, and evaluation as required. Checksum-verified model downloads can be reused when compatible, but they do not make old fitted artifacts compatible with changed code. See [integration notes](../integration/tembed/README.md) and [validation](validation.md) for the relevant checks.

## Imported and constructed package revisions

Record CSV and constructed packages include validator and contract code in their preparation identity. Tightened path validation or other contract changes can therefore invalidate an older package even when its visible rows have not changed. Preserve its original directory, submitted specification, exported runs and source checkout. Reimport under a new dataset identifier, or generate and review a new package under the current implementation; never edit an old manifest or checksum to make it pass. Curated DBLP–ACM can be re-prepared from the pinned archive after preserving earlier artifacts. Changes confined to the record-intake contract do not by themselves require refitting acquired diamonds or Airfoil models; use their dependency checks to decide.

The shared storage-boundary update changes preparation identity for **all** packages and fitting identity for numeric predictors. Preserve existing data and model evidence, re-prepare the curated datasets, and refit each numeric dataset with `python scripts/train_prediction.py --dataset DATASET_ID --archive-existing`. Imported and generated packages still require their own reviewed publication. Metadata-derived paths now reject symlinked descendants; copy package directories into the configured data root instead of linking individual prepared packages. A trusted configured root may itself be relocated.

Portable bundles also bind runtime source identity. A bundle recorded before an output-relevant API or validation change may require the original compatible source to reproduce, even if its included records still match. The old run, video or report remains historical evidence. A fresh run under the new source must receive new provenance rather than inheriting the earlier identity.
