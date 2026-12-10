# Benchmark boundary

Studio is an optional application within the TEmBed repository. `source.py` resolves the enclosing source tree using [benchmark-source.json](../../benchmark-source.json), validates its required files, and reports repository revision, scoped dirty state, source path, content hash, and adapter version. Bootstrap performs read-only validation; it does not fetch, reset, or initialize a benchmark copy.

The source contract is version 2. The actual Git revision identifies the complete repository for provenance. A separate `source_hash` identifies relevant benchmark files and configurations. Default execution rejects modified relevant benchmark source, while Studio-only edits and ignored generated artifacts do not make the benchmark dirty. Explicit development mode records deviations. The reviewed base revision is historical context, not a requirement to keep HEAD at that commit.

`serialization.py` confines upstream path setup and calls the benchmark’s row, column, and table serializers. Standalone value retrieval uses explicitly disclosed header/value text; it is not claimed to be the benchmark’s contextual cell-pooling implementation. Text checkpoints run through SentenceTransformers in an isolated worker. TARTE and native TabDPT call the shared adapters with pinned local artifact resolution and bounded CPU settings. Reference retrieval metrics and BIRD annotations resolve through this same source boundary. Studio’s exact matrix search is appropriate for its bounded candidate sets.

No model or reference-metric implementation is copied. Model inputs, source coordinates, labels, candidate filtering, and timings normalize into the versioned API trace. Serving/index construction does not receive evaluation labels. Tests verify identities, self exclusion, actual value occurrence, duplicate-sensitive transformations, label independence, target isolation, and replay.

## Development and shared changes

A normal checkout uses the enclosing repository. From the repository root:

```sh
python3 studio/scripts/studio.py check
python3 studio/scripts/studio.py run --development
```

For deliberate experiments against another full checkout, run from `studio/`:

```sh
TEMBED_BENCHMARK_ROOT=/path/to/table-representation-evals python3 -m integration.tembed.source --development
TEMBED_BENCHMARK_ROOT=/path/to/table-representation-evals python3 scripts/studio.py run --development
```

Relative override paths resolve against the caller’s working directory. `TEMBED_BENCHMARK_ROOT` requires explicit development mode; `TEMBED_DEVELOPMENT=1` also enables that mode. Do not use an override to present development evidence as a clean release run.

Changes to shared serializers, metrics, approach interfaces, adapters, or source configuration should include Studio compatibility checks in the same PR. Run source tests and all three scenario conformance checks, then refit/recalibrate where identities change. The current tests validate the declared Studio slices, not every benchmark task or Qdrant deployment. Controlled-vector ranking agreement alone does not establish end-to-end encoder equivalence.

## Replay and release identity

Trace schema 1.1 records the benchmark `source_hash` and Studio runtime/specification hashes. Repository revision, checkout path, and dirty state remain provenance, while replay/cache compatibility follows output-relevant content, artifacts, and runtime. A UI-only or documentation-only commit does not by itself alter computational identity. Relevant source or recipe changes require new evidence; running services reject source drift until restarted.

Historical schema 1.0 traces from the standalone Studio repository lack this source-hash contract. Preserve their original evidence and use the archived standalone checkout to replay them. The integrated application rejects legacy replay explicitly rather than treating the migration as an equivalent experiment. See [migration notes](../../docs/migration.md).

The full source checkout preserves the benchmark’s path-based approach loading and configuration discovery. Studio does not require the benchmark’s broad conda setup or unrelated nested dependencies. The bundled TARTE implementation is loaded through its required modules, with hash-verified local downloads; its separate lock keeps the NumPy/FastText runtime away from the API/native predictor environment.
