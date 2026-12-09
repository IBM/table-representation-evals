# Reusable scenarios and shared task families

Start with a familiar data task in the [use-case planner](../docs/planning.md), or open a benchmark workspace directly. Scenarios bind existing tasks, compatible datasets and reviewed defaults in [registry.json](registry.json). A new scenario can reuse a dataset without new UI routing, copied data or executable code. Each scenario offers optional guidance and detailed evidence for the same experiment.

| Task | Brief | First concept | Detailed investigation |
| --- | --- | --- | --- |
| Find the right data | [Grounded analytics](grounded-analytics/brief.md) | Similar vocabulary can hide different relationships | Does a representation retain structure after controlling sampling and token coverage? |
| Match the same product | [Catalog matching](catalog-matching/brief.md) | Similar descriptions need not identify the same product | Which errors come from representation, candidate scope, or incomplete labels? |
| Predict a value | [Prediction readiness](prediction-readiness/brief.md) | Useful similarity does not guarantee useful prediction | How do raw features, embeddings, and native predictors compare under the same valid split? |

The table introduces the original examples. [DBLP–ACM](../docs/data-import.md) adds bibliographic identity retrieval; [Airfoil](../docs/regression-data.md) adds numeric prediction in dB with its own grouped split and fitted models. These five curated packages use acquired, hash-verified data through three shared task-family renderers. Availability depends on local preparation and model setup.

Users can also [import record collections](../docs/data-import.md), [import numeric data](../docs/regression-data.md), or [construct a controlled example](../docs/generated-examples.md), then save reviewed scenarios. The [primers](../docs/primers/README.md) explain the concepts using separately labeled teaching examples.

## Data and preparation

Each tracked `manifest.json` is an authored schema-version-2 scenario specification. Preparation writes a runtime manifest beside the generated data in `studio/artifacts/data/prepared/<dataset>/`, or under a configured data root. It records serving data, separate labels, split definitions, and fitted artifact identities without modifying the authored specification. Data readiness does not imply that every optional model or evaluation is available.

Source URLs, byte hashes, and acquisition terms live in [sources.lock.json](../studio_data/sources.lock.json). Authored manifests select source records through `preparation.source_ids`. Preparation and API metadata resolve those same records, and generated evidence retains the resolved descriptors. See [data provenance](../docs/data-provenance.md) for dataset scope and preparation checks.

## Inspect and reproduce a run

The [API contract](../api/contract.md) defines schema 1.2 run traces. Inspect the actual model-visible inputs, source and recipe identities, candidate scope, labels, outcomes, errors, and timings before interpreting a result. Recipe export and full trace export refer to the same request and provenance. Replay recomputes that request after checking identity compatibility; an ordinary repeated submission can reuse a matching cache.

The evaluation commands produce case IDs, task-specific metrics, coverage, and reproduction commands. Keep attempted and completed counts, partial labels, failures, and cold/warm timing distinctions visible. Large generated artifacts stay outside source Git. Evaluation labels remain separate from serving inputs.

These are bounded Studio experiments, not full benchmark reruns. Compare results within each declared task, split, and candidate scope; retrieval, structural sensitivity, and prediction error do not form a single universal score. See [validation](../docs/validation.md) for checks and interpretation limits.
