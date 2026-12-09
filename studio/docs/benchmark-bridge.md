# Continue an experiment outside Studio

Studio can read the enclosing TEmBed task, dataset, and approach catalogs, export supported benchmark configurations, import aggregate results, and export portable interactive experiments. These are separate operations: a full upstream benchmark is a new experiment, while portable reproduction recomputes a recorded Studio request under its recorded protocol.

## Export a TEmBed configuration

`GET /api/benchmark/catalog` returns the source-identified upstream catalog and the narrower set of supported export mappings. The first mappings cover the record-retrieval task on Amazon–Google and DBLP–ACM with MiniLM, E5, and Granite text encoders. A custom scenario bound to either dataset uses that same mapping. Imported private datasets need a reviewed upstream adapter before export.

Submit `POST /api/benchmark/export` with:

```json
{"scenario_id":"catalog-matching","recipe_ids":["minilm"],"top_k":50}
```

The response includes the real run configuration, YAML, a suggested `configs/runs/<name>.yaml` filename, and the corresponding `python run_experiments.py <name>` command. Save the YAML in that location in the intended TEmBed checkout, prepare the upstream data/environment, and run the command there. Studio does not launch this workload automatically or modify benchmark algorithms.

Each export gets a content-identified experiment plus a fresh attempt folder. Reusing the same YAML reuses its folder; upstream may skip an existing `results.json`. Export again for a fresh attempt.

Review these limitations before running:

- Row retrieval uses the **full upstream dataset and test suite**. The runner ignores `max_queries` for this task, so the export rejects that parameter. `top_k` controls ranking length, not workload size.
- Upstream candidates include all rows except the query. Studio can use cross-source filtering, different slices, and different annotation coverage. Exported runs are not protocol-equivalent Studio replays.
- The upstream loader uses a model repository name without enforcing Studio's revision and file hashes. The export records Studio's desired pins separately and marks model/protocol equivalence unverified. Upstream prefixes, truncation, and tie handling can differ; E5 prefix handling particularly matters.
- Studio's TF-IDF row control is unavailable in this export because the upstream TF-IDF declaration has no row-retrieval support.

## Import an aggregate result

Submit `POST /api/benchmark/import` with `results` containing the upstream `results.json` object, optional `resolved_config` containing the corresponding `config.yaml` as text or a JSON object, and optional `source` metadata. Task, dataset, and approach identities must agree when both files provide them. YAML is parsed safely; referenced paths, interpolation, modules, and commands are never executed.

The report retains numeric aggregates, unknown fields, the supplied configuration, and missing provenance. Supplied source identifiers remain **unverified**. Aggregate files do not establish case predictions, paired outcomes, split membership, error slices, or checkpoint identity. Studio does not manufacture these fields or infer case-level evidence from a dataset name.

## Portable Studio bundles

`GET /api/runs/<run-id>/bundle` exports a completed, failed, or cancelled trace as a versioned JSON experiment. The bundle carries its normalized request, task/dataset/scenario declarations, source and recipe identities, selection, and expected stable outputs. Add `?include_data=true` to explicitly include the exact serving tables and effective evaluation annotations. Data is excluded by default; model weights and fitted executable objects are never included. Export rejects attaching changed data to an old trace.

`POST /api/experiments/inspect` accepts that bundle directly and reports readiness plus each missing prerequisite. This is read-only. Content hashes detect changed bundle contents; they do not authenticate an author or establish that supplied annotations are true.

Keep the exported JSON file intact when transferring it. The Studio transfer panel preserves its text; parsing and rewriting it in another language can change numeric types such as `1.0` to `1` and invalidate the recorded content identity.

To inspect and reproduce locally, use the Studio environment:

```sh
.venv/bin/python scripts/reproduce.py --bundle experiment.json --inspect
.venv/bin/python scripts/reproduce.py --bundle experiment.json --artifact-root artifacts/reproductions/attempt-1
```

The output directory must be new. Reproduction starts a fresh Python process with an isolated metadata registry and run database, verifies the recorded source/runtime, task protocol, prepared data, annotations, and allowlisted recipes, then submits the recorded request. It does not require or read the original run database. Included imported data works without its original CSV files; excluded data must be prepared locally with matching hashes. Curated metadata comes from the installed reviewed registry. Unknown executable task or model instructions cannot enter through a bundle.

Bundles are bounded to 32 MiB. Included serving data supports up to 128 tables, 128 columns per table, and 20,000 total records. Pair judgments must reference existing unique record IDs; annotations stay separate from the serving tables. A recorded development/evaluation split is preserved when exporting and recomputing effective annotations.

The initial recomputation scope is fixed-recipe retrieval and structural comparison. Prediction requires restoring the exact dataset/split and fitting the recorded pipeline; task-aware selection requires its calibration and operator-plan environment. These bundles are inspectable but do not automatically recompute. Partial or failed original outputs also remain inspectable rather than being represented as a successful reproducibility check.

`reproduction.json` contains the new trace, expected and observed output signatures, and explicit comparison flags. Rankings/scores, metrics, structural similarities, exact equality, and witnesses are compared with floating-point values rounded to six decimals. Timings, cache behavior, and local checkpoint locations are excluded. Model revision, file hashes, executable implementation identity, device, and library versions remain checked. A mismatch is reported as a mismatch; the expected signature is never rewritten to fit the new result.

The CLI deadline defaults to 600 seconds and can be set with `--timeout-seconds` between 1 and 1800. A deadline stops the isolated process and its model workers; inspect `reproduce.log` for failure details.
