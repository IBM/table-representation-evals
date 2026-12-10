"""Versioned experiment bundles and isolated, verified recomputation.

Only existing Studio handlers execute. Bundle metadata never names executable
modules, model files, shell commands, or a destination path.
"""

from __future__ import annotations

import copy
import atexit
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Literal

from pydantic import Field

from api import data, retrieval
from api.models import RunRequest
from studio_data import registry, store
from studio_data.contracts import Contract, DatasetPackage, ScenarioTemplate, TaskSpec
from studio_data.errors import InputValidationError


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
MAX_BUNDLE_BYTES = 32 * 1024 * 1024
RECIPES = {"tfidf", "exact", "minilm", "e5", "granite", "tarte", "raw-xgb", "minilm-xgb", "tabdpt"}
EXPLORATION_EVALUATION = {"available": False, "reason": "Exploration withholds task annotations and quality metrics."}
_PROCESS_LOCK = threading.RLock()
_PROCESSES: set[subprocess.Popen] = set()
_STOPPING = False


def allow_reproductions() -> None:
    global _STOPPING
    with _PROCESS_LOCK:
        _STOPPING = False


def _stop_process(process) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=20)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def stop_reproductions(*, closing: bool = True) -> None:
    """Stop active subprocesses on API shutdown or cancellation of its sole job."""
    global _STOPPING
    with _PROCESS_LOCK:
        if closing:
            _STOPPING = True
        active = list(_PROCESSES)
    for process in active:
        _stop_process(process)


atexit.register(stop_reproductions)


class IncludedData(Contract):
    serving: dict[str, Any]
    evaluation: dict[str, Any]


class PortableBundle(Contract):
    kind: Literal["studio_experiment"] = "studio_experiment"
    bundle_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    original_run_id: str = Field(min_length=1, max_length=128)
    request: RunRequest
    task: TaskSpec
    dataset: DatasetPackage
    scenario: ScenarioTemplate
    sources: list[dict[str, Any]] = Field(default_factory=list, max_length=30)
    provenance: dict[str, Any]
    selection: dict[str, Any]
    expected: dict[str, Any]
    included_data: IncludedData | None = None


def _bounded_json(value, *, limit=MAX_BUNDLE_BYTES) -> bytes:
    nodes = 0

    def check(item, depth=0):
        nonlocal nodes
        nodes += 1
        if depth > 40 or nodes > 2_000_000:
            raise InputValidationError("Bundle JSON nesting or item count exceeds the supported bound.")
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise InputValidationError("Bundle JSON object keys must be strings.")
            for child in item.values():
                check(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                check(child, depth + 1)
        elif isinstance(item, float) and not math.isfinite(item):
            raise InputValidationError("Bundle numbers must be finite.")
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise InputValidationError("Bundles contain JSON values only.")
    check(value)
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(content) > limit:
        raise InputValidationError("Portable bundles are limited to 32 MiB.")
    return content


def _round(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(item) for item in value]
    return value


def output_signature(run: dict) -> dict:
    """Compare outputs and quality, excluding timings, paths, and cache state."""
    results = []
    keys = ("recipe_id", "level", "kind", "status", "metrics", "candidate_scope", "exact", "witness",
            "triplet_pass", "similarities", "selected_similarity", "triplet_margin", "tie", "prediction")
    for result in run.get("results", []):
        item = {key: result[key] for key in keys if key in result}
        if "ranked_items" in result:
            item["ranked"] = [{key: row[key] for key in ("id", "score", "annotation") if key in row}
                              for row in result["ranked_items"]]
        results.append(item)
    return _round({"status": run["status"], "results": results})


def _task_hash(task: dict) -> str:
    task = copy.deepcopy(task)
    task.pop("title", None)
    for metric in task.get("metrics", []):
        metric.pop("title", None)
    return retrieval.digest(task)


def _dataset_hash(dataset: dict) -> str:
    return retrieval.digest({key: dataset[key] for key in
                             ("schema_version", "id", "version", "origin", "preparation_handler")})


def _content_hash(bundle: PortableBundle) -> str:
    from api.engine import _benchmark_content_identity, _studio_content_identity
    p = bundle.provenance
    return retrieval.digest({"request": bundle.request.model_dump(mode="json"), "data_hash": p["data_hash"],
                             "recipe_identity": p["recipe_identity"], "studio": _studio_content_identity(p["studio"]),
                             "benchmark": _benchmark_content_identity(p["benchmark"]), "evaluation_hash": p["evaluation_hash"],
                             "selection": bundle.selection, "execution_identity": p["execution_identity"]})


def _validate_data(included: IncludedData, family: str):
    serving, evaluation = included.serving, included.evaluation
    metadata = serving.get("metadata", {})
    if not isinstance(metadata, dict) or not isinstance(metadata.get("generation", {}), dict):
        raise InputValidationError("Included serving metadata and generation declarations must be JSON objects.")
    generated = metadata.get("origin") == "synthetic_constructed"
    generation = metadata.get("generation", {})
    if generated and (family != "record_retrieval" or generation.get("candidate_policy") != "same_partition_cross_source"
                      or generation.get("label_policy") not in ("preserves", "invalidates")):
        raise InputValidationError("Constructed data requires the reviewed partitioned identity protocol.")
    partitions = {}
    tables = serving.get("tables")
    if not isinstance(tables, list) or not 1 <= len(tables) <= 128:
        raise InputValidationError("Included data requires 1–128 serving tables.")
    table_ids, record_ids, total = set(), set(), 0
    for table in tables:
        if not isinstance(table, dict):
            raise InputValidationError("Included tables must be JSON objects.")
        tid = table.get("id")
        if not isinstance(tid, str) or not tid or len(tid) > 256 or tid in table_ids:
            raise InputValidationError("Included table IDs must be nonempty, unique, and bounded.")
        table_ids.add(tid)
        cols = table.get("columns")
        if not isinstance(cols, list) or not 1 <= len(cols) <= 128:
            raise InputValidationError("Included tables require 1–128 columns.")
        ids = [column.get("id") if isinstance(column, dict) else column for column in cols]
        if any(not isinstance(cid, str) or not cid or len(cid) > 256 for cid in ids) or len(set(ids)) != len(ids):
            raise InputValidationError("Included column IDs must be nonempty, unique, and bounded.")
        rows = table.get("rows")
        if not isinstance(rows, list):
            raise InputValidationError("Included table rows must be an array.")
        seen = set()
        total += len(rows)
        for row in rows:
            if not isinstance(row, dict):
                raise InputValidationError("Included records must be JSON objects.")
            rid, values = row.get("id"), row.get("values")
            if not isinstance(rid, str) or not rid or len(rid) > 256 or rid in seen:
                raise InputValidationError("Included row IDs must be nonempty, unique within a table, and bounded.")
            if family == "record_retrieval" and rid in record_ids:
                raise InputValidationError("Record retrieval requires globally unique record IDs.")
            seen.add(rid)
            record_ids.add(rid)
            if generated:
                if row.get("partition") not in ("train", "valid", "test"):
                    raise InputValidationError("Constructed included records require valid latent partitions.")
                partitions[rid] = row["partition"]
            if not isinstance(values, dict) or set(values) - set(ids):
                raise InputValidationError("Included row values must refer to declared columns.")
            if any(isinstance(value, (dict, list)) or isinstance(value, str) and len(value) > 16384 for value in values.values()):
                raise InputValidationError("Included feature values must be bounded JSON scalars.")
    if not 1 <= total <= 20000:
        raise InputValidationError("Included serving data must contain 1–20,000 records.")
    pairs = evaluation.get("pairs", [])
    if not isinstance(pairs, list) or len(pairs) > 100000:
        raise InputValidationError("Included pair judgments exceed the supported bound.")
    if generated and generation["label_policy"] == "invalidates" and (pairs or evaluation.get("relevance") or evaluation.get("available")):
        raise InputValidationError("Invalidated constructed data cannot include quality annotations.")
    judged = {}
    for pair in pairs:
        if (not isinstance(pair, dict) or pair.get("left_id") not in record_ids
                or pair.get("right_id") not in record_ids or pair.get("left_id") == pair.get("right_id")):
            raise InputValidationError("Included pair judgments must reference distinct existing records.")
        if pair.get("label") not in (0, 1) or pair.get("split", "test") not in ("train", "valid", "test"):
            raise InputValidationError("Included pair labels or split names are unsupported.")
        if generated and not (partitions[pair["left_id"]] == partitions[pair["right_id"]] == pair.get("split")):
            raise InputValidationError("Constructed pair annotations cannot cross latent partitions.")
        key = tuple(sorted((pair["left_id"], pair["right_id"])))
        value = (pair["label"], pair.get("split", "test"))
        if key in judged and judged[key] != value:
            raise InputValidationError("Included pair judgments conflict across labels or splits.")
        judged[key] = value


def validate_bundle(value: PortableBundle | dict) -> PortableBundle:
    raw = value.model_dump(mode="json") if isinstance(value, PortableBundle) else value
    _bounded_json(raw)
    bundle = PortableBundle.model_validate(raw)
    canonical = bundle.model_dump(mode="json")
    if bundle.bundle_id != retrieval.digest({key: item for key, item in canonical.items() if key != "bundle_id"}):
        raise InputValidationError("Bundle integrity hash does not match its contents.")
    p = bundle.provenance
    try:
        if p["content_hash"] != _content_hash(bundle):
            raise InputValidationError("Bundle request, selection, or provenance differs from the recorded run content.")
        identity = p["execution_identity"]
        if (identity["task_id"] != bundle.task.id or identity["dataset_id"] != bundle.dataset.id
                or identity["task_sha256"] != _task_hash(bundle.task.model_dump(mode="json"))
                or identity["dataset_sha256"] != _dataset_hash(bundle.dataset.model_dump(mode="json"))):
            raise InputValidationError("Bundle task or dataset declaration differs from the recorded protocol.")
        if (bundle.request.scenario_id != bundle.scenario.id or bundle.scenario.dataset_id != bundle.dataset.id
                or bundle.scenario.task_id != bundle.task.id or bundle.task.id not in bundle.dataset.task_ids):
            raise InputValidationError("Bundle request/scenario/task/dataset bindings are inconsistent.")
        try:
            registry._validate_capabilities(bundle.task.model_dump(mode="json"), bundle.request.model_dump(mode="json"))
            registry._validate_defaults({**bundle.task.default_request, **bundle.scenario.default_request})
        except ValueError as exc:
            raise InputValidationError("Bundle request or scenario defaults are incompatible with the declared task.") from exc
        chosen = bundle.selection["selected_recipe_ids"]
        if not isinstance(chosen, list) or not chosen or len(chosen) > 6 or len(chosen) != len(set(chosen)):
            raise InputValidationError("Bundle selection must identify 1–6 unique recipes.")
        if any(rid not in RECIPES for rid in chosen + bundle.request.recipe_ids) or set(chosen) != set(p["recipe_identity"]):
            raise InputValidationError("Bundle contains an unsupported recipe or inconsistent selected recipe identities.")
        if (not isinstance(bundle.expected.get("results"), list) or len(bundle.expected["results"]) > 30
                or any(not isinstance(item, dict) or item.get("recipe_id") not in chosen
                       or item.get("status") not in ("completed", "failed") for item in bundle.expected["results"])):
            raise InputValidationError("Bundle expected output signature is missing.")
        if bundle.included_data:
            _validate_data(bundle.included_data, bundle.task.family)
            serving = bundle.included_data.serving
            if p["data_hash"] != retrieval.digest({"tables": serving["tables"], "metadata": serving.get("metadata", {})}):
                raise InputValidationError("Included serving data differs from the recorded run.")
            if p["evaluation_hash"] != retrieval.digest(bundle.included_data.evaluation):
                raise InputValidationError("Included evaluation annotations differ from the recorded run.")
    except (KeyError, TypeError) as exc:
        raise InputValidationError("Bundle provenance is incomplete or malformed.") from exc
    return bundle


def _evaluation(request, loader):
    if request.evaluation_mode == "exploration":
        return copy.deepcopy(EXPLORATION_EVALUATION)
    evaluation = copy.deepcopy(loader(request.scenario_id))
    # The engine's split helper is shared when present; older source snapshots
    # without split-aware requests cannot reproduce a newer recorded bundle.
    split = getattr(request, "evaluation_split", None)
    if split is not None:
        from api.engine import evaluation_for_request
        evaluation = evaluation_for_request(request, evaluation)
    return evaluation


def export_run_bundle(run: dict, include_data: bool = False, *, data_loader=None, evaluation_loader=None) -> dict:
    if run.get("status") not in ("completed", "failed", "cancelled"):
        raise InputValidationError("Wait for a terminal run before exporting a portable experiment.")
    sid = run["scenario_id"]
    identity = registry.execution_identity(sid)
    if identity != run.get("provenance", {}).get("execution_identity"):
        raise InputValidationError("The run's task/dataset contract is unavailable or changed; restore its recorded catalog before exporting.")
    descriptor = registry.get_scenario(sid)
    scenario = {key: descriptor[key] for key in ScenarioTemplate.model_fields if key in descriptor}
    scenario["default_request"] = {key: value for key, value in scenario["default_request"].items() if key != "scenario_id"}
    request = RunRequest.model_validate(run["request"])
    included = None
    if include_data:
        included = {"serving": copy.deepcopy((data_loader or data.load_scenario)(sid)),
                    "evaluation": _evaluation(request, evaluation_loader or data.load_evaluation)}
    bundle = PortableBundle(bundle_id="0" * 64, original_run_id=run["id"], request=request,
                            task=registry.task_for_scenario(sid), dataset=registry.get_dataset(sid), scenario=scenario,
                            sources=store.scenario_sources(sid), provenance=copy.deepcopy(run["provenance"]),
                            selection=copy.deepcopy(run["selection"]), expected=output_signature(run), included_data=included)
    result = bundle.model_dump(mode="json")
    result["bundle_id"] = retrieval.digest({key: value for key, value in result.items() if key != "bundle_id"})
    return validate_bundle(result).model_dump(mode="json")


def _portable_recipe_identity(identity: dict):
    # Locations are not model identity. File hashes, model revisions, executable
    # implementation hashes, device, and library versions remain checked.
    return {key: value for key, value in identity.items() if key != "checkpoint_path"}


def inspect_bundle(value: PortableBundle | dict) -> dict:
    from api.engine import code_identity, benchmark_identity, _studio_content_identity, _benchmark_content_identity
    bundle = validate_bundle(value)
    p = bundle.provenance
    checks = []

    def check(name, ready, detail):
        checks.append({"id": name, "ready": bool(ready), "detail": detail})

    supported = bundle.request.operation in ("search", "compare") and bundle.request.policy == "fixed"
    check("execution_scope", supported,
          "Fixed-recipe retrieval and structural comparison are supported. Prediction requires dataset-scoped fresh fitting; task-aware selection requires its calibration/operator-plan environment.")
    check("complete_outputs", bundle.expected.get("status") == "completed" and bool(bundle.expected["results"])
          and all(item.get("status") == "completed" for item in bundle.expected["results"]),
          "Recomputation comparison requires a fully completed original run; failed or partial traces remain inspectable.")
    try:
        check("studio_source_runtime", _studio_content_identity(p["studio"]) == _studio_content_identity(code_identity()),
              "Restore the recorded Studio source, locked specifications, Python/platform, and package versions.")
        check("benchmark_source", _benchmark_content_identity(p["benchmark"]) == _benchmark_content_identity(benchmark_identity()),
              "Restore the recorded enclosing benchmark content, repository identity, and adapter version.")
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.warning("Portable source verification failed", exc_info=exc)
        check("source_verification", False, "The recorded source and runtime could not be verified. Check the Studio server log and restore the recorded environment.")
    try:
        installed_task = registry.get_task(bundle.task.id)
        check("task_protocol", _task_hash(installed_task) == p["execution_identity"]["task_sha256"],
              "Only an installed allowlisted task with the recorded execution contract can run.")
        dataset = bundle.dataset.model_dump(mode="json")
        if bundle.dataset.id in registry.dataset_ids():
            local = registry.get_dataset(bundle.dataset.id)
            binding = _dataset_hash(local) == _dataset_hash(dataset)
            prepared = store.preparation_identity(bundle.dataset.id)
        else:
            binding = bundle.dataset.origin in ("real_imported", "synthetic_constructed") and bundle.dataset.preparation_handler == "imported" and bundle.dataset.specification is not None
            prepared = store.preparation_identity_for(dataset, bundle.sources) if binding else None
        if bundle.scenario.id in registry.scenario_ids():
            local_scenario = registry.get_scenario(bundle.scenario.id)
            binding = binding and local_scenario["dataset_id"] == bundle.dataset.id and local_scenario["task_id"] == bundle.task.id
        check("dataset_protocol", binding and prepared == p["execution_identity"]["preparation"],
              "The dataset preparation/source identity must match; new inline imported or constructed metadata is installed only in the isolated reproduction registry.")
    except (OSError, KeyError, ValueError, data.DataUnavailable) as exc:
        LOGGER.warning("Portable task or dataset verification failed", exc_info=exc)
        check("task_dataset_binding", False, "The recorded task and dataset could not be verified. Check the Studio server log and restore the recorded package.")
    for rid, identity in p["recipe_identity"].items():
        if bundle.request.operation == "predict":
            check(f"recipe:{rid}", False, "Fitted prediction artifacts are not loaded from portable bundles; restore data and fresh-fit the recorded pipeline.")
            continue
        try:
            installed = retrieval.recipe_metadata(rid)
            check(f"recipe:{rid}", installed.get("available", True) and _portable_recipe_identity(installed) == _portable_recipe_identity(identity),
                  "Install the recorded allowlisted recipe, verified checkpoint files, and dependency versions; checkpoint location may differ.")
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("Portable recipe verification failed", exc_info=exc)
            check(f"recipe:{rid}", False, "The recorded recipe could not be verified. Check the Studio server log and install its verified checkpoint and dependencies.")
    if bundle.included_data:
        check("data_annotations", True, "Explicitly included JSON data and annotations match the recorded content hashes.")
    else:
        try:
            load_id = bundle.scenario.id
            if load_id not in registry.scenario_ids():
                load_id = next((sid for sid in registry.scenario_ids()
                                if registry.get_scenario(sid)["dataset_id"] == bundle.dataset.id
                                and registry.get_scenario(sid)["task_id"] == bundle.task.id), load_id)
            serving = data.load_scenario(load_id)
            evaluation = _evaluation(bundle.request.model_copy(update={"scenario_id": load_id}), data.load_evaluation)
            check("data_annotations", retrieval.digest({"tables": serving["tables"], "metadata": serving.get("metadata", {})}) == p["data_hash"]
                  and retrieval.digest(evaluation) == p["evaluation_hash"],
                  "Locally prepared serving data and annotations must match the recorded hashes.")
        except (KeyError, ValueError, data.DataUnavailable) as exc:
            LOGGER.warning("Portable data or annotation verification failed", exc_info=exc)
            check("data_annotations", False, "Include the exact data explicitly or prepare the recorded package locally. Check the Studio server log for verification details.")
    ready = all(item["ready"] for item in checks)
    return {"schema_version": "1.0", "bundle_id": bundle.bundle_id, "can_reproduce": ready,
            "readiness": "ready" if ready else "missing_prerequisites" if supported else "unsupported",
            "prerequisites": checks,
            "limitations": ["Bundle hashes verify content consistency, not the author's identity or the truth of supplied annotations.",
                            "Comparison covers stable output IDs/scores, metrics, and structural witnesses rounded to six decimals; timings and cache behavior are excluded.",
                            "The original run database is never required. Models and executable code are never loaded from bundle payloads."]}


def _install_binding(bundle):
    dataset = bundle.dataset.model_dump(mode="json")
    scenario = bundle.scenario.model_dump(mode="json")
    if bundle.dataset.id not in registry.dataset_ids():
        registry.register_package(dataset, scenario)
    elif bundle.scenario.id not in registry.scenario_ids():
        registry.register_scenario(scenario)


def _reproduce_here(value, artifact_root: Path) -> dict:
    """Only called by the isolated CLI worker after environment initialization."""
    from api.engine import Engine
    from workers.processes import stop_all_workers
    bundle = validate_bundle(value)
    if registry.LOCAL_REGISTRY_PATH.exists() or (artifact_root / "run").exists():
        raise InputValidationError("Reproduction requires a fresh isolated registry and run directory.")
    readiness = inspect_bundle(bundle)
    if not readiness["can_reproduce"]:
        raise InputValidationError("Reproduction prerequisites are unmet: " + "; ".join(item["id"] for item in readiness["prerequisites"] if not item["ready"]))
    _install_binding(bundle)
    if registry.execution_identity(bundle.scenario.id) != bundle.provenance["execution_identity"]:
        raise InputValidationError("Installed task/dataset identity differs from the recorded protocol.")
    serving = bundle.included_data.serving if bundle.included_data else None
    evaluation = bundle.included_data.evaluation if bundle.included_data else None
    engine = Engine(artifact_root / "run", data_loader=(lambda _: copy.deepcopy(serving)) if serving is not None else None,
                    evaluation_loader=(lambda _: copy.deepcopy(evaluation)) if evaluation is not None else None)
    try:
        run = engine.submit(bundle.request, wait=True, force=True)
        actual = output_signature(run)
        provenance_match = all(run["provenance"].get(key) == bundle.provenance.get(key)
                               for key in ("data_hash", "evaluation_hash", "execution_identity"))
        selection_match = run["selection"] == bundle.selection
        return {"schema_version": "1.0", "bundle_id": bundle.bundle_id, "original_run_id": bundle.original_run_id,
                "matched": actual == bundle.expected and provenance_match and selection_match,
                "comparison": {"output_signature_equal": actual == bundle.expected, "data_protocol_equal": provenance_match,
                               "selection_equal": selection_match, "expected": bundle.expected, "actual": actual},
                "run": run, "original_database_used": False}
    finally:
        stop_all_workers()
        engine.close()


def reproduce_bundle(value: PortableBundle | dict, *, artifact_root: Path, timeout_seconds: int = 600) -> dict:
    """Recompute in a fresh process; the caller supplies a new local output folder."""
    bundle = validate_bundle(value)
    if not 1 <= timeout_seconds <= 1800:
        raise InputValidationError("Reproduction timeout must be between 1 and 1800 seconds.")
    with _PROCESS_LOCK:
        if _STOPPING:
            raise InputValidationError("Studio is shutting down; portable reproduction is not accepted.")
    artifact_root = Path(artifact_root).resolve()
    artifact_root.mkdir(parents=True, exist_ok=False)
    input_path = artifact_root / "experiment.json"
    input_path.write_bytes(_bounded_json(bundle.model_dump(mode="json")))
    env = os.environ.copy()
    env.update(TEMBED_ARTIFACT_ROOT=str(artifact_root), TEMBED_REGISTRY_PATH=str(artifact_root / "registry.json"),
               TEMBED_DATA_ROOT=str(store.DATA_ROOT), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    with (artifact_root / "reproduce.log").open("w") as log:
        with _PROCESS_LOCK:
            if _STOPPING:
                raise InputValidationError("Studio is shutting down; portable reproduction is not accepted.")
            process = subprocess.Popen([sys.executable, str(ROOT / "scripts/reproduce.py"), "--bundle", str(input_path),
                                        "--artifact-root", str(artifact_root), "--worker"], cwd=ROOT, env=env,
                                       stdout=log, stderr=log)
            _PROCESSES.add(process)
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            _stop_process(process)
            raise InputValidationError("Portable reproduction exceeded its bounded deadline; inspect reproduce.log.") from exc
        except BaseException:
            _stop_process(process)
            raise
        finally:
            with _PROCESS_LOCK:
                _PROCESSES.discard(process)
    output = artifact_root / "reproduction.json"
    if not output.is_file() or output.stat().st_size > 64 * 1024 * 1024:
        raise InputValidationError("The reproduction process did not produce a bounded result; inspect reproduce.log.")
    result = json.loads(output.read_text())
    if "error" in result:
        LOGGER.error("Portable reproduction worker failed: %s", result["error"])
        raise RuntimeError("Portable reproduction failed. Check the Studio server log and reproduction log for details.")
    return result
