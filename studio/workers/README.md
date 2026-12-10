# Model worker boundary

`encoders.py` runs MiniLM, E5, and Granite R2 in a persistent spawned process. Exact checkpoint and tokenizer/config hashes are verified before inference. Results retain actual prefixed text, token IDs/decoded model input, full/used token counts, truncation, dimensions, normalization, device, package versions, and phase timings. Corpus vectors and their input traces persist in checksum-verified NPZ/JSON caches managed by `api/retrieval.py`.

`structural.py` talks JSON lines to `structural_runtime.py` in `.venv-structural`. This separate dependency lock supports the TEmBed TARTE implementation and FastText. It verifies every artifact and replaces only upstream download resolution with pinned local paths. TARTE supports table comparisons; it has no natural-language query alignment. Numerical preprocessing is fitted independently on each frozen variant and disclosed. No random weights substitute for missing checkpoints.

`native_predictor.py` is a pickleable facade retaining training features/labels, with actual inference in a spawned worker. It reuses the benchmark's TabDPT adapter and the public TabDPT 1.3 checkpoint with bounded CPU context. Native predictions are kept distinct from embedding evaluation. `studio_data/prediction.py` places all fitted predictor loading/inference behind a further process boundary so XGBoost is never loaded by an API request thread. Explicit finalizers close nested worker pools.

The optional `TEMBED_STRUCTURAL_PYTHON` selects an equivalent isolated structural interpreter. `TEMBED_TORCH_THREADS` defaults to four. The in-process debug switches in encoder/native/prediction modules are for standalone diagnostics, not the normal API. Artifacts and worker logs stay in ignored Studio storage, outside the benchmark source directories. Missing or failed workers produce explicit availability/error states.

From `studio/`, run `python3 scripts/studio.py check --models --structural` for genuine inference smoke checks. These synthetic control inputs verify worker behavior, not research performance; scenario metrics are recorded separately.
