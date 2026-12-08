from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("TEMBED_DATA_ROOT", ROOT / "artifacts" / "data")).resolve()
SCENARIO_IDS = ("grounded-analytics", "catalog-matching", "prediction-readiness")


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
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def scenario_specification(scenario_id: str) -> dict:
    """Read an authored scenario specification without requiring prepared data."""
    if scenario_id not in SCENARIO_IDS:
        raise ValueError(f"Unknown scenario: {scenario_id}")
    path = ROOT / "scenarios" / scenario_id / "manifest.json"
    try:
        specification = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{scenario_id} scenario specification is missing or unreadable.") from exc
    if not isinstance(specification, dict) or specification.get("scenario_id") != scenario_id:
        raise DataUnavailable(f"{scenario_id} scenario specification has an invalid identity.")
    return specification


def scenario_sources(scenario_id: str) -> list[dict]:
    """Resolve declared source IDs from the single acquisition lock."""
    specification = scenario_specification(scenario_id)
    source_ids = specification.get("preparation", {}).get("source_ids")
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
    if scenario_id not in SCENARIO_IDS:
        raise ValueError(f"Unknown scenario: {scenario_id}")
    return {
        "scenario_specification_sha256": sha256(ROOT / "scenarios" / scenario_id / "manifest.json"),
        "source_lock_sha256": sha256(ROOT / "studio_data" / "sources.lock.json"),
        "preparation_code_sha256": canonical_hash({
            name: sha256(Path(__file__).resolve().parent / name)
            for name in ("acquisition.py", "prepare.py", "store.py")
        }),
    }


def prepared_manifest(scenario_id: str) -> dict:
    """Read generated state; source-controlled manifests describe scenarios only."""
    identity = preparation_identity(scenario_id)
    path = DATA_ROOT / "prepared" / scenario_id / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataUnavailable(f"{scenario_id} preparation manifest is missing or unreadable. Run python scripts/prepare_data.py.") from exc
    if manifest.get("schema_version") != 2 or manifest.get("scenario_id") != scenario_id:
        raise DataUnavailable("Unsupported preparation manifest. Prepare new artifacts; historical evidence is not migrated automatically.")
    if manifest.get("preparation_identity") != identity:
        raise DataUnavailable(f"{scenario_id} preparation specification changed; prepare and verify its data again.")
    if manifest.get("benchmark", {}).get("source_hash") != benchmark_provenance()["source_hash"]:
        raise DataUnavailable(f"{scenario_id} benchmark source changed; prepare new data and refit prediction artifacts before using them.")
    return manifest


def verified_artifact(scenario_id: str, kind: str) -> Path:
    manifest = prepared_manifest(scenario_id)
    reference = manifest.get("artifacts", {}).get(kind, {})
    folder = (DATA_ROOT / "prepared" / scenario_id).resolve()
    relative = reference.get("path")
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise DataUnavailable(f"{scenario_id} {kind} artifact is not declared in its preparation manifest.")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise DataUnavailable("Prepared artifact path escapes its scenario directory.")
    expected = reference.get("sha256")
    if not path.is_file() or not expected or sha256(path) != expected:
        raise DataUnavailable(f"{scenario_id} {kind} artifact does not match its manifest; prepare and verify it again.")
    return path


def record_model_evidence(scenario_id: str, path: Path, recipe_ids: list[str]) -> None:
    """Update generated preparation state after fitting or evidence verification."""
    manifest = prepared_manifest(scenario_id)
    folder = (DATA_ROOT / "prepared" / scenario_id).resolve()
    relative = str(path.resolve().relative_to(folder))
    manifest.update(status="measured", measured_recipes=list(recipe_ids), evidence_bundle=relative)
    manifest["artifacts"]["models"] = {"path": relative, "sha256": sha256(path)}
    write_json(folder / "manifest.json", manifest)


def _load(scenario_id: str, kind: str) -> dict:
    path = verified_artifact(scenario_id, kind)
    return json.loads(path.read_text())


def load_scenario(scenario_id: str) -> dict:
    """Load only serving data; this never opens an evaluation label file."""
    return _load(scenario_id, "serving")


def load_evaluation(scenario_id: str) -> dict:
    """Load evaluation information separately, after serving/ranking."""
    evaluation = _load(scenario_id, "evaluation")
    if scenario_id == "prediction-readiness":
        # Development evidence is derived from its separately hash-verified
        # fitted-model manifest. Serving rows and held-out targets stay intact.
        from .prediction import model_manifest
        fitted = model_manifest()
        if fitted.get("recipes"):
            if fitted.get("evaluation_labels_sha256") != sha256(DATA_ROOT / "prepared" / scenario_id / "evaluation.json"):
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
