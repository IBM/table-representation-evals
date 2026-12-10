# Catalog and experiment contracts

Studio separates a user's scenario from the dataset and task it uses. The authored
catalog is `scenarios/registry.json`; prepared data and private catalog entries are
local artifacts. A scenario can reuse an existing dataset without copying its
serving data or labels.

## Definitions

- `ScenarioTemplate`: title, guidance, task and dataset bindings, and request defaults.
- `DatasetPackage`: version, supported tasks, data origin, specification location,
  and an approved preparation handler.
- `TaskSpec`: operation and representation capabilities, input/output descriptions,
  candidate rules, metrics, supported transformations, and a task-family renderer.
- `ExperimentSpec`: exact task/dataset versions, recipes, split, candidate protocol,
  constraints, seeds, and dependency identities.
- `EvaluationReport`: experiment reference, case and aggregate results, coverage,
  failures, measured costs, provenance, and limitations.

The schemas are in `studio_data/contracts.py`. Their current version is `1.0`.
Unknown versions, unknown fields, invalid paths, unsupported task bindings, and
invalid request defaults are rejected. Task implementations are reviewed source
code; metadata cannot name a Python module or upload executable logic.

## Add a scenario using existing data

Add a scenario entry to `scenarios/registry.json` with a unique ID and existing
`task_id` and `dataset_id`. The dataset must explicitly support that task. Use
ordinary `RunRequest` defaults without a `scenario_id`; Studio supplies the
selected scenario ID. This requires no UI routing or API endpoint change.

For a private local scenario, call `studio_data.registry.register_scenario` with
the same entry. It writes `artifacts/registry.json`, which is ignored by Git.
`TEMBED_REGISTRY_PATH` can select another local metadata file. Local entries
cannot replace curated IDs or add task implementations. The registry is read
dynamically, so a new scenario becomes discoverable without a server restart.

The available task-family renderers are `analytics`, `record_retrieval`, and
`regression`. Scenarios receive their operations, levels, defaults, and renderer
from the task descriptor. Keep explanation changes in scenario metadata rather
than changing execution parameters merely to alter displayed wording.

## Prepare and validate datasets

Existing authored dataset manifests remain under their scenario directories.
The registry resolves their path and preparation handler. Acquisition reads the
selected source IDs from `studio_data/sources.lock.json`; requests for one
dataset do not acquire unrelated source assets.

`python scripts/prepare_data.py --offline --dataset catalog-matching` prepares
that registered package from locally cached, hash-verified sources. Repeat
`--dataset` to select more packages. The Python interface is
`studio_data.prepare.prepare_all(offline=True, dataset_ids=["catalog-matching"])`.
The default preparation workflow skips imported packages because their import
workflow is responsible for validating and publishing those artifacts.

Serving and evaluation artifacts remain separate. A metadata-only scenario
resolves to the same canonical dataset directory and rebinds its displayed ID;
it does not copy labels into serving inputs or alter the dataset's content hash.

## Identity and compatibility

Execution identity includes the selected task protocol and dataset preparation
identity. Presentation-only titles and guidance do not change it. Source-lock
identity includes the selected dataset's sources, so adding an unrelated source
does not invalidate existing data.

Changes to preparation code, selected source bytes, execution specifications,
or the benchmark source require fresh preparation or evidence as appropriate.
The registry migration does not silently bless older preparation hashes.
Historical traces remain historical evidence; inspect them with their original
provenance and use explicit replay compatibility checks before recomputing.

## Checks

Run `python -m unittest discover -s tests -p test_registry.py -v` and the existing
preparation and API checks. Registry checks cover metadata-only scenarios,
label separation, identity boundaries, capability validation, local registration,
source selection, and versioned report serialization.
