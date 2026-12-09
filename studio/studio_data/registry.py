"""Validated catalog declarations; identifiers never select executable imports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any

from .contracts import DatasetPackage, RegistrySpec, ScenarioTemplate


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "scenarios" / "registry.json"
LOCAL_REGISTRY_PATH = Path(os.environ.get("TEMBED_REGISTRY_PATH", ROOT / "artifacts" / "registry.json"))
_WRITE_LOCK = threading.RLock()
_DEFAULT_KEYS = {
    "operation", "level", "recipe_ids", "query", "phrase", "table_id", "record_id",
    "example_id", "evaluation_query_id", "k", "transformation", "column_id", "seed",
    "candidate_scope", "serialization", "feature_overrides", "witness", "policy", "budget_ms", "evaluation_mode",
}


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _read(path: Path, *, optional=False) -> dict:
    if optional and not path.exists():
        return {"schema_version": "1.0", "tasks": [], "datasets": [], "scenarios": []}
    if path.stat().st_size > 2_000_000:
        raise ValueError("Registry metadata exceeds the supported size.")
    return RegistrySpec.model_validate_json(path.read_text()).model_dump(mode="json")


def _load() -> dict[str, dict[str, dict]]:
    authored = _read(REGISTRY_PATH)
    local = _read(LOCAL_REGISTRY_PATH, optional=True)
    if local["tasks"]:
        raise ValueError("Local catalog metadata cannot add executable task implementations.")
    result = {}
    for kind in ("tasks", "datasets", "scenarios"):
        items = authored[kind] + local[kind]
        result[kind] = {item["id"]: item for item in items}
        if len(result[kind]) != len(items):
            raise ValueError(f"Duplicate {kind} identifiers in the registry.")
    for dataset in result["datasets"].values():
        if any(task_id not in result["tasks"] for task_id in dataset["task_ids"]):
            raise ValueError(f"Dataset {dataset['id']} refers to an unknown task.")
    for task in result["tasks"].values():
        _validate_defaults(task["default_request"])
    for scenario in result["scenarios"].values():
        if scenario["id"] in result["datasets"] and scenario["dataset_id"] != scenario["id"]:
            raise ValueError("A scenario cannot shadow another dataset identifier.")
        task = result["tasks"].get(scenario["task_id"])
        dataset = result["datasets"].get(scenario["dataset_id"])
        if task is None or dataset is None or task["id"] not in dataset["task_ids"]:
            raise ValueError(f"Scenario {scenario['id']} has an unsupported task/dataset binding.")
        defaults = {**task["default_request"], **scenario["default_request"]}
        _validate_defaults(defaults)
        _validate_capabilities(task, defaults, require_interactive=False)
    return result


def validate_registry() -> dict[str, int]:
    return {kind: len(items) for kind, items in _load().items()}


def scenario_ids() -> tuple[str, ...]:
    return tuple(_load()["scenarios"])


def dataset_ids() -> tuple[str, ...]:
    return tuple(_load()["datasets"])


def task_ids() -> tuple[str, ...]:
    return tuple(_load()["tasks"])


def get_task(task_id: str) -> dict:
    try:
        return copy.deepcopy(_load()["tasks"][task_id])
    except KeyError as exc:
        raise ValueError(f"Unknown task: {task_id}") from exc


def get_dataset(identifier: str) -> dict:
    registry = _load()
    if identifier in registry["scenarios"]:
        identifier = registry["scenarios"][identifier]["dataset_id"]
    try:
        return copy.deepcopy(registry["datasets"][identifier])
    except KeyError as exc:
        raise ValueError(f"Unknown dataset: {identifier}") from exc


def dataset_id(identifier: str) -> str:
    return get_dataset(identifier)["id"]


def get_scenario(scenario_id: str) -> dict:
    registry = _load()
    try:
        scenario = copy.deepcopy(registry["scenarios"][scenario_id])
    except KeyError as exc:
        raise ValueError(f"Unknown scenario: {scenario_id}") from exc
    task = registry["tasks"][scenario["task_id"]]
    scenario.update(
        task_family=task["family"], renderer=task["renderer"], operations=task["operations"],
        levels=task["levels"], operation_levels=task["operation_levels"],
        task_support=task["support"],
        default_request={**task["default_request"], **scenario["default_request"], "scenario_id": scenario_id},
    )
    return scenario


def task_for_scenario(scenario_id: str) -> dict:
    return get_task(get_scenario(scenario_id)["task_id"])


def _validate_defaults(values: dict) -> None:
    if set(values) - _DEFAULT_KEYS:
        raise ValueError("Defaults contain unsupported request fields.")
    from api.models import RunRequest
    RunRequest(scenario_id="registry-validation", **values)


def _validate_capabilities(task: dict, values: dict, *, require_interactive=True) -> None:
    operation = values.get("operation")
    if require_interactive and task["support"] != "interactive":
        raise ValueError("This task is not available for interactive execution.")
    if operation not in task["operations"]:
        raise ValueError("This operation is not supported by the selected task.")
    if values.get("level") not in task["operation_levels"].get(operation, task["levels"]):
        raise ValueError("This representation level is not supported by the selected task and operation.")
    if values.get("transformation", "none") not in task["allowed_transformations"]:
        raise ValueError("This transformation is not supported by the selected task.")


def validate_request(values: dict) -> None:
    _validate_capabilities(task_for_scenario(values.get("scenario_id")), values)


def execution_identity(scenario_id: str) -> dict:
    """Hash only the selected execution contract; presentation is not evidence."""
    from .store import preparation_identity

    scenario = get_scenario(scenario_id)
    task = task_for_scenario(scenario_id)
    dataset = get_dataset(scenario["dataset_id"])
    task.pop("title", None)
    for metric in task["metrics"]:
        metric.pop("title", None)
    dataset_contract = {
        key: dataset[key]
        for key in ("schema_version", "id", "version", "origin", "preparation_handler")
    }
    return {
        "schema_version": "1.0",
        "task_id": task["id"], "task_version": task["version"], "task_sha256": _hash(task),
        "dataset_id": dataset["id"], "dataset_version": dataset["version"],
        "dataset_sha256": _hash(dataset_contract),
        "preparation": preparation_identity(dataset["id"]),
    }


def _register(kind: str, value: dict, contract) -> dict:
    parsed = contract.model_validate(value).model_dump(mode="json")
    with _WRITE_LOCK:
        existing = _load()
        if parsed["id"] in existing[kind]:
            raise ValueError(f"{kind.capitalize()} identifier already exists: {parsed['id']}")
        local = _read(LOCAL_REGISTRY_PATH, optional=True)
        local[kind].append(parsed)
        # Validate in memory before atomically replacing durable local metadata.
        authored = _read(REGISTRY_PATH)
        if kind == "datasets":
            if any(task_id not in existing["tasks"] for task_id in parsed["task_ids"]):
                raise ValueError("Dataset refers to an unknown task.")
            if parsed["id"] in existing["scenarios"] or parsed["preparation_handler"] != "imported":
                raise ValueError("Local datasets must use a new identifier and the import workflow.")
        else:
            task = existing["tasks"].get(parsed["task_id"])
            dataset = existing["datasets"].get(parsed["dataset_id"])
            if task is None or dataset is None or task["id"] not in dataset["task_ids"]:
                raise ValueError("Scenario has an unsupported task/dataset binding.")
            if parsed["id"] in existing["datasets"] and parsed["dataset_id"] != parsed["id"]:
                raise ValueError("A scenario cannot shadow another dataset identifier.")
            defaults = {**task["default_request"], **parsed["default_request"]}
            _validate_defaults(defaults)
            _validate_capabilities(task, defaults, require_interactive=False)
        RegistrySpec.model_validate(local)
        if sum(len(authored[key]) + len(local[key]) for key in ("tasks", "datasets", "scenarios")) > 1100:
            raise ValueError("The local registry is full.")
        content = json.dumps(local, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if len(content.encode()) > 2_000_000:
            raise ValueError("Local registry metadata exceeds the supported size.")
        LOCAL_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        pending = LOCAL_REGISTRY_PATH.with_suffix(".pending")
        pending.write_text(content)
        pending.replace(LOCAL_REGISTRY_PATH)
    return parsed


def register_scenario(value: dict) -> dict:
    return _register("scenarios", value, ScenarioTemplate)


def register_dataset(value: dict) -> dict:
    return _register("datasets", value, DatasetPackage)


def register_package(dataset: dict, scenario: dict) -> dict:
    """Publish an imported dataset and its scenario in one registry replacement."""
    package = DatasetPackage.model_validate(dataset).model_dump(mode="json")
    template = ScenarioTemplate.model_validate(scenario).model_dump(mode="json")
    with _WRITE_LOCK:
        existing = _load()
        if package["id"] in existing["datasets"] or package["id"] in existing["scenarios"]:
            raise ValueError("Dataset identifier already exists.")
        if template["id"] in existing["scenarios"] or (
                template["id"] in existing["datasets"] and template["id"] != package["id"]):
            raise ValueError("Scenario identifier already exists.")
        if package["origin"] not in ("real_imported", "synthetic_constructed") or package["preparation_handler"] != "imported":
            raise ValueError("Local packages must use the import workflow.")
        if any(task_id not in existing["tasks"] for task_id in package["task_ids"]):
            raise ValueError("Dataset refers to an unknown task.")
        task = existing["tasks"].get(template["task_id"])
        if (template["dataset_id"] != package["id"] or task is None
                or task["id"] not in package["task_ids"]):
            raise ValueError("Scenario has an unsupported task/dataset binding.")
        defaults = {**task["default_request"], **template["default_request"]}
        _validate_defaults(defaults)
        _validate_capabilities(task, defaults, require_interactive=False)
        local = _read(LOCAL_REGISTRY_PATH, optional=True)
        local["datasets"].append(package)
        local["scenarios"].append(template)
        RegistrySpec.model_validate(local)
        authored = _read(REGISTRY_PATH)
        if sum(len(authored[key]) + len(local[key]) for key in ("tasks", "datasets", "scenarios")) > 1100:
            raise ValueError("The local registry is full.")
        content = json.dumps(local, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if len(content.encode()) > 2_000_000:
            raise ValueError("Local registry metadata exceeds the supported size.")
        LOCAL_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        pending = LOCAL_REGISTRY_PATH.with_suffix(".pending")
        pending.write_text(content)
        pending.replace(LOCAL_REGISTRY_PATH)
    return {"dataset": package, "scenario": template}


class ScenarioMapping(Mapping):
    """Compatibility view for callers that previously used a fixed dictionary."""

    def __getitem__(self, key):
        try:
            return get_scenario(key)
        except ValueError as exc:
            if str(exc).startswith("Unknown scenario:"):
                raise KeyError(key) from exc
            raise

    def __iter__(self):
        return iter(scenario_ids())

    def __len__(self):
        return len(scenario_ids())


class ScenarioIdentifiers(Sequence):
    def __getitem__(self, index):
        return scenario_ids()[index]

    def __len__(self):
        return len(scenario_ids())
