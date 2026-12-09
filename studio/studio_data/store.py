from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import tempfile

from .registry import ScenarioIdentifiers, dataset_id, get_dataset
from .paths import child_path, confined_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("TEMBED_DATA_ROOT", ROOT / "artifacts" / "data")).resolve()
SCENARIO_IDS = ScenarioIdentifiers()


class DataUnavailable(RuntimeError):
    """The requested verified data artifact has not been prepared."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    if path.is_symlink():
        raise ValueError("JSON output cannot replace a symbolic link.")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=".json-", suffix=".tmp", dir=path.parent)
    pending = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prepared_folder(identifier: str) -> Path:
    """Resolve package metadata under the configured prepared-data root."""
    return child_path(child_path(DATA_ROOT, "prepared"), identifier)


def _specification_path(relative: str) -> Path:
    if not isinstance(relative, str) or not relative.startswith("scenarios/"):
        raise DataUnavailable("Dataset specifications must stay inside the scenarios directory.")
    try:
        return child_path(ROOT / "scenarios", relative[len("scenarios/"):])
    except ValueError as exc:
        raise DataUnavailable("Dataset specification has an unsafe storage path.") from exc


def scenario_specification(scenario_id: str) -> dict:
    """Resolve the dataset specification independently of scenario presentation."""
    descriptor = get_dataset(scenario_id)
    if descriptor["specification"] is not None:
        return copy.deepcopy(descriptor["specification"])
    path = _specification_path(descriptor["specification_path"])
    try:
        specification = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{scenario_id} scenario specification is missing or unreadable.") from exc
    if not isinstance(specification, dict) or specification.get("scenario_id") != descriptor["id"]:
        raise DataUnavailable(f"{scenario_id} scenario specification has an invalid identity.")
    return specification


def scenario_sources(scenario_id: str) -> list[dict]:
    """Resolve declared source IDs from the single acquisition lock."""
    specification = scenario_specification(scenario_id)
    source_ids = specification.get("preparation", {}).get("source_ids")
    if source_ids == [] and get_dataset(scenario_id)["origin"] in ("real_imported", "synthetic_constructed"):
        return []
    if not isinstance(source_ids, list) or not source_ids or not all(isinstance(value, str) and value for value in source_ids):
        raise DataUnavailable(f"{scenario_id} must declare a nonempty list of preparation source IDs.")
    if len(set(source_ids)) != len(source_ids):
        raise DataUnavailable(f"{scenario_id} declares duplicate preparation source IDs.")
    try:
        lock = json.loads((ROOT / "studio_data" / "sources.lock.json").read_text())
        assets = lock["assets"]
        indexed = {asset["id"]: asset for asset in assets}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataUnavailable("The acquisition source lock is missing or invalid.") from exc
    if len(indexed) != len(assets):
        raise DataUnavailable("The acquisition source lock contains duplicate source IDs.")
    unknown = [source_id for source_id in source_ids if source_id not in indexed]
    if unknown:
        raise DataUnavailable(f"{scenario_id} declares unknown preparation source IDs: {', '.join(unknown)}.")
    return [indexed[source_id] for source_id in source_ids]


def benchmark_provenance() -> dict:
    """Record the inspected benchmark without binding artifacts to UI-only commits."""
    from integration.tembed.source import SourceError, resolve_source
    try:
        source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
    except SourceError as exc:
        raise DataUnavailable(f"Benchmark source cannot be verified: {exc}") from exc
    return {key: getattr(source, key) for key in (
        "repository_url", "revision", "source_hash", "dirty", "adapter_version",
    )}


def preparation_identity(scenario_id: str) -> dict:
    descriptor = get_dataset(scenario_id)
    return preparation_identity_for(descriptor, scenario_sources(scenario_id))


def preparation_identity_for(descriptor: dict, sources: list[dict]) -> dict:
    """Compute an identity before a newly validated package is published."""
    if descriptor["specification_path"]:
        specification_path = _specification_path(descriptor["specification_path"])
        specification_hash = sha256(specification_path)
        specification = json.loads(specification_path.read_text())
    else:
        specification = descriptor["specification"]
        specification_hash = canonical_hash(specification)
    code_files = ["acquisition.py", "prepare.py", "store.py", "paths.py", "errors.py"]
    format_id = specification.get("preparation", {}).get("format")
    if descriptor["preparation_handler"] == "imported" or format_id == "record_csv_v1":
        code_files.extend(["record_import.py", "contracts.py"])
    if "regression" in descriptor["task_ids"]:
        code_files.append("regression.py")
    if descriptor["origin"] == "synthetic_constructed":
        code_files.extend(["generation.py", "../workers/generation_worker.py", "../requirements-generation.lock"])
    return {
        "scenario_specification_sha256": specification_hash,
        "source_lock_sha256": canonical_hash(sources),
        "dataset_contract_sha256": canonical_hash({
            key: descriptor[key] for key in ("id", "version", "origin", "preparation_handler")
        }),
        "preparation_code_sha256": canonical_hash({
            name: sha256(Path(__file__).resolve().parent / name)
            for name in code_files
        }),
    }


def prepared_manifest(scenario_id: str) -> dict:
    """Read generated state; source-controlled manifests describe scenarios only."""
    scenario_id = dataset_id(scenario_id)
    try:
        path = child_path(prepared_folder(scenario_id), "manifest.json")
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{scenario_id} preparation manifest is missing or unreadable. Run python scripts/prepare_data.py.") from exc
    if manifest.get("schema_version") != 2 or manifest.get("scenario_id") != scenario_id:
        raise DataUnavailable("Unsupported preparation manifest. Prepare new artifacts; historical evidence is not migrated automatically.")
    try:
        identity = preparation_identity(scenario_id)
    except DataUnavailable as exc:
        raise DataUnavailable(f"{scenario_id} preparation specification changed; prepare and verify its data again.") from exc
    if manifest.get("preparation_identity") != identity:
        raise DataUnavailable(f"{scenario_id} preparation specification changed; prepare and verify its data again.")
    if manifest.get("benchmark", {}).get("source_hash") != benchmark_provenance()["source_hash"]:
        raise DataUnavailable(f"{scenario_id} benchmark source changed; prepare new data and refit prediction artifacts before using them.")
    return manifest


def verified_artifact(scenario_id: str, kind: str) -> Path:
    scenario_id = dataset_id(scenario_id)
    manifest = prepared_manifest(scenario_id)
    reference = manifest.get("artifacts", {}).get(kind, {})
    folder = prepared_folder(scenario_id)
    relative = reference.get("path")
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise DataUnavailable(f"{scenario_id} {kind} artifact is not declared in its preparation manifest.")
    try:
        path = child_path(folder, relative)
    except ValueError as exc:
        raise DataUnavailable("Prepared artifact has an unsafe storage path.") from exc
    expected = reference.get("sha256")
    if not path.is_file() or not expected or sha256(path) != expected:
        raise DataUnavailable(f"{scenario_id} {kind} artifact does not match its manifest; prepare and verify it again.")
    return path


def record_model_evidence(scenario_id: str, path: Path, recipe_ids: list[str]) -> None:
    """Update generated preparation state after fitting or evidence verification."""
    scenario_id = dataset_id(scenario_id)
    manifest = prepared_manifest(scenario_id)
    folder = prepared_folder(scenario_id)
    path = confined_path(DATA_ROOT, path)
    try:
        relative = path.relative_to(folder).as_posix()
    except ValueError as exc:
        raise DataUnavailable("Model evidence escapes its prepared package.") from exc
    manifest.update(status="measured", measured_recipes=list(recipe_ids), evidence_bundle=relative)
    manifest["artifacts"]["models"] = {"path": relative, "sha256": sha256(path)}
    write_json(folder / "manifest.json", manifest)


def _load(scenario_id: str, kind: str) -> dict:
    path = verified_artifact(scenario_id, kind)
    return json.loads(path.read_text())


def load_scenario(scenario_id: str) -> dict:
    """Load only serving data; this never opens an evaluation label file."""
    payload = _load(scenario_id, "serving")
    if scenario_id != dataset_id(scenario_id):
        payload["id"] = scenario_id
    return payload


def load_evaluation(scenario_id: str) -> dict:
    """Load evaluation information separately, after serving/ranking."""
    evaluation = _load(scenario_id, "evaluation")
    canonical_id = dataset_id(scenario_id)
    if "regression" in get_dataset(scenario_id)["task_ids"]:
        # Development evidence is derived from its separately hash-verified
        # fitted-model manifest. Serving rows and held-out targets stay intact.
        from .prediction import model_manifest
        fitted = model_manifest(canonical_id)
        if fitted.get("recipes"):
            if fitted.get("evaluation_labels_sha256") != sha256(child_path(prepared_folder(canonical_id), "evaluation.json")):
                raise DataUnavailable("Prediction evaluation labels differ from the measured fitted artifacts.")
            if fitted["split_identity"] != evaluation["split"]["identity"]:
                raise DataUnavailable("Prediction development evidence belongs to a different data split.")
            evaluation["development_metrics"] = {
                recipe_id: {
                    "quality": spec["metrics"]["development"]["rmse"],
                    "rmse": spec["metrics"]["development"]["rmse"],
                    "direction": "lower",
                    "latency_p95_ms": spec["timings"]["warm_p95_ms"],
                    "metric": "RMSE",
                    "latency_scope": "training-process single-record pipeline, excludes outer artifact validation/IPC",
                    "recipe_identity": spec["configuration"],
                }
                for recipe_id, spec in fitted["recipes"].items()
            }
    return evaluation
