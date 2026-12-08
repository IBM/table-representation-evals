# Artifact compatibility

Use a complete TEmBed Git checkout with Studio under `studio/`, and follow [installation](installation.md). Recreate environments from their locks when moving checkouts; copying virtual environments between paths is unsupported.

Runs record the repository revision plus separate content identities for benchmark source, Studio runtime code, and recipe specifications. Output-relevant changes invalidate replay, caches, or fitted artifacts. Changes confined to UI/documentation do not invalidate computational compatibility merely because the repository revision changed.

Current run traces use schema 1.1 and prepared-data manifests use schema 2. Legacy traces without the benchmark source-hash contract are rejected for replay. Keep their original exports, source checkout, runtime, and assets to reproduce them; do not edit provenance fields to make an incompatible trace appear current.

After changing data preparation or model configuration, preserve existing evidence and regenerate preparation, fitted predictors, and evaluation as required. Checksum-verified model downloads can be reused when compatible, but they do not make old fitted artifacts compatible with changed code. See [integration notes](../integration/tembed/README.md) and [validation](validation.md) for the relevant checks.
