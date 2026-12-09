"""Common task execution, explicit selection, and reproducible run lifecycle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
import uuid

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from api import data, retrieval, transforms
from api.models import RunRequest
from api.store import RunStore
from integration.tembed.source import SOURCE_EXCLUDES
from studio_data import registry as task_registry


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
VERSION = "0.4.0"
RUNTIME_PATHS = ("api", "workers", "integration", "studio_data", "requirements.lock",
                 "requirements-structural.lock", "benchmark-source.json", "manifests", "scenarios")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _files_hash(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def runtime_files_identity() -> dict:
    sources = [p for folder in ("api", "workers", "integration", "studio_data") for p in (ROOT / folder).rglob("*.py")]
    specifications = [ROOT / name for name in ("requirements.lock", "requirements-structural.lock", "benchmark-source.json")]
    # Catalog additions and unrelated datasets must not invalidate every run.
    # Selected task/data declarations are recorded and checked per experiment.
    # Recipe manifests are checked through the selected recipe identities.
    return {"source_hash": _files_hash(sources), "specification_hash": _files_hash(specifications)}


def _repository_state() -> dict:
    """Record Git provenance without treating UI/docs edits as runtime changes."""
    try:
        revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all", "--", *RUNTIME_PATHS, *SOURCE_EXCLUDES],
            text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, True
    return {"revision": revision, "dirty": dirty}


def code_identity() -> dict:
    identity = runtime_files_identity()
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "sentence-transformers", "transformers", "xgboost", "tabdpt"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {**_repository_state(), **identity, "version": VERSION,
            "runtime": {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}}


def _studio_content_identity(identity: dict) -> dict:
    return {key: identity[key] for key in ("source_hash", "specification_hash", "version", "runtime")}


def _benchmark_content_identity(identity: dict) -> dict:
    return {key: identity[key] for key in ("source_hash", "repository_url", "adapter_version")}


def benchmark_identity() -> dict:
    from integration.tembed.source import resolve_source
    return asdict(resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1"))


def prediction_module():
    return importlib.import_module("studio_data.prediction")


def calibration_identity(request: RunRequest, data_hash: str) -> dict:
    """Bind development measurements to the protocol actually being selected."""
    keys = (("operation", "evaluation_mode") if request.operation == "predict" else
            ("operation", "level", "k", "serialization", "candidate_scope", "table_id", "evaluation_mode"))
    return {"version": 1, "data_hash": data_hash,
            "execution_identity": task_registry.execution_identity(request.scenario_id),
            "protocol": {key: getattr(request, key) for key in keys}}


def evaluation_for_request(request: RunRequest, evaluation: dict) -> dict:
    """Bind annotations to an explicit split without changing serving inputs."""
    evaluation = copy.deepcopy(evaluation)
    task = task_registry.task_for_scenario(request.scenario_id)
    if request.evaluation_split == "development" and request.operation == "predict":
        raise ValueError("Prediction batches use held-out evaluation rows; development inference is not exposed.")
    if request.evaluation_split and request.evaluation_mode != "exploration":
        if task["family"] == "record_retrieval":
            split = "valid" if request.evaluation_split == "development" else "test"
            evaluation["pairs"] = [p for p in evaluation.get("pairs", []) if p.get("split") == split]
            evaluation.pop("relevance", None)
        elif task["family"] == "analytics" and request.operation == "search":
            evaluation["queries"] = [q for q in evaluation.get("queries", []) if q.get("split") == request.evaluation_split]
            allowed = {str(q["id"]) for q in evaluation["queries"]}
            evaluation["relevance"] = {k: v for k, v in evaluation.get("relevance", {}).items() if k in allowed}
        evaluation.setdefault("metadata", {})["active_evaluation_split"] = request.evaluation_split
    return evaluation


def capabilities(dataset_id: str | None = None) -> list[dict]:
    result = [
        {"id": "tfidf", "label": "TF-IDF lexical control", "kind": "lexical", "available": True,
         "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"],
         "description": "Corpus-fitted word and bigram TF-IDF; a transparent lexical control."},
        {"id": "exact", "label": "Exact relational control", "kind": "exact", "available": True,
         "operations": ["compare"], "levels": ["table"],
         "description": "Typed relation equality preserves duplicate multiplicity; no learned embedding is involved."},
    ]
    try:
        from workers.encoders import available_recipes
        for spec in available_recipes():
            reason = None if spec.get("available") else "The pinned checkpoint is unavailable or invalid. Check the Studio server log and run scripts/prepare_models.py."
            if spec.get("reason"):
                LOGGER.warning("Encoder %s is unavailable: %s", spec["id"], spec["reason"])
            result.append({"id": spec["id"], "label": spec.get("label", spec.get("name", spec["id"])),
                           "kind": "embedding", "available": spec.get("available", False),
                           "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"],
                           "description": spec.get("description", "Pinned neural text encoder with visible input coverage."),
                           "metadata": {**spec, "reason": reason}, "reason": reason})
    except Exception as exc:
        LOGGER.warning("Encoder availability check failed", exc_info=exc)
        result.append({"id": "minilm", "label": "MiniLM", "kind": "embedding", "available": False,
                       "operations": ["search", "compare"], "levels": ["table", "column", "cell", "row", "workflow"],
                       "description": "Pinned semantic text encoder.", "reason": "Encoder availability could not be verified. Check the Studio server log and prepare the pinned models."})
    try:
        from workers.structural import recipe_metadata as structural_metadata
        spec = structural_metadata("tarte")
        result.append({"id": "tarte", "label": spec.get("label", "TARTE structural encoder"), "kind": "embedding",
                       "available": spec.get("available", False), "operations": ["compare"], "levels": ["table"],
                       "description": "Pretrained table graph encoder for anchor-relative structural comparison; no natural-language retrieval alignment is claimed.",
                       "metadata": spec, "reason": None if spec.get("available") else "The pinned structural environment/checkpoint is unavailable."})
    except (ImportError, FileNotFoundError):
        pass
    if dataset_id is not None and not any(task_registry.get_task(tid)["family"] == "regression"
                                          for tid in task_registry.get_dataset(dataset_id)["task_ids"]):
        return result
    try:
        for spec in prediction_module().recipes(dataset_id=dataset_id or "prediction-readiness"):
            result.append(dict(spec, kind="predictor", operations=["predict"], levels=["row"],
                               label=spec.get("label", spec["id"]), available=spec.get("available", False)))
    except (ImportError, FileNotFoundError, data.DataUnavailable) as exc:
        LOGGER.warning("Prediction artifact availability check failed", exc_info=exc)
        for rid, label in (("raw-xgb", "Raw features + XGBoost"), ("minilm-xgb", "MiniLM + XGBoost"), ("tabdpt", "Native TabDPT")):
            result.append({"id": rid, "label": label, "kind": "predictor", "available": False,
                           "operations": ["predict"], "levels": ["row"], "description": "Fitted prediction pipeline.",
                           "reason": "The fitted prediction artifact is unavailable. Check the Studio server log and prepare or refit the pipeline."})
    return result


class Cancelled(RuntimeError):
    pass


class ReplayConflict(ValueError):
    pass


class Engine:
    calibration_identity = staticmethod(calibration_identity)

    def __init__(self, artifact_root: Path | None = None, data_loader=None, evaluation_loader=None):
        self.artifact_root = artifact_root or Path(os.environ.get("TEMBED_ARTIFACT_ROOT", ROOT / "artifacts")) / "studio"
        self.store = RunStore(self.artifact_root / "runs.sqlite3")
        self.store.recover_interrupted()
        self.data_loader = data_loader or data.load_scenario
        self.evaluation_loader = evaluation_loader or data.load_evaluation
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="studio")
        self.events: dict[str, threading.Event] = {}
        self._event_lock = threading.Lock()
        self._idle = threading.Condition(self._event_lock)
        self._closed = False
        self._code = code_identity()
        self._benchmark = benchmark_identity()
        self.calibration_path = self.artifact_root / "calibration.json"

    def close(self, wait=True):
        with self._event_lock:
            self._closed = True
            for event in self.events.values():
                event.set()
        # Let queued jobs record a terminal cancellation; cancelling Future
        # objects directly would strand their persisted runs in "queued".
        self.executor.shutdown(wait=wait, cancel_futures=False)
        if wait:
            # HTTP wait=True runs execute in the caller's thread, outside this
            # executor; their persisted terminal states must also finish.
            with self._idle:
                self._idle.wait_for(lambda: not self.events)

    def _assert_runtime_unchanged(self):
        try:
            observed = runtime_files_identity()
        except OSError as exc:
            raise ReplayConflict("Serving source or pinned configuration is missing or unreadable. Restore it and restart Studio.") from exc
        expected = {key: self._code[key] for key in observed}
        if observed != expected:
            raise ReplayConflict("Serving source or pinned configuration changed while this process was running. Restart Studio before creating or replaying runs.")
        try:
            current_benchmark = benchmark_identity()
        except RuntimeError as exc:
            raise ReplayConflict(f"Benchmark source changed while Studio was running: {exc}") from exc
        if (_benchmark_content_identity(current_benchmark) != _benchmark_content_identity(self._benchmark)
                or current_benchmark["root"] != self._benchmark["root"]):
            raise ReplayConflict("Benchmark source identity changed while Studio was running. Restart Studio with the intended checkout.")
        # Repository commits can change without changing either executing
        # component (for example a primer or UI edit). Record the current revision
        # while preserving compatibility through the content identities above.
        self._code = {**self._code, **_repository_state()}
        self._benchmark = current_benchmark

    def _normalize(self, request: RunRequest, payload: dict) -> RunRequest:
        values = request.model_dump()
        task = task_registry.task_for_scenario(request.scenario_id)
        if "level" not in request.model_fields_set:
            levels = task["operation_levels"].get(request.operation, task["levels"])
            values["level"] = task["default_request"]["level"] if task["default_request"]["level"] in levels else levels[0]
        if request.operation not in data.SCENARIOS[request.scenario_id]["operations"]:
            raise ValueError("This operation is not supported by the selected scenario.")
        task_registry.validate_request(values)
        if request.example_id:
            example = next((e for e in payload.get("examples", []) if str(e.get("id")) == request.example_id), None)
            if example is None:
                raise ValueError("Unknown example ID.")
            for key in ("query", "record_id", "table_id", "witness"):
                if key == "table_id" and request.operation == "search" and request.level == "workflow":
                    continue  # Null explicitly requests discovery-driven scope.
                if not values.get(key) and example.get(key) is not None:
                    values[key] = example[key]
        if request.operation == "predict":
            values["level"] = "row"
            if not values["record_id"]:
                raise ValueError("Choose a held-out record for prediction.")
            table, record = data.get_record(payload, values["record_id"], values["table_id"])
            target = payload.get("metadata", {}).get("target_column", payload.get("metadata", {}).get("target"))
            if isinstance(target, dict):
                target = target.get("name")
            allowed = {c["id"] for c in data.columns(table)}
            if target in allowed or target in record["values"]:
                raise ValueError("Prediction serving data contains its target; refusing a leaking input.")
            if any(k not in allowed or k == target for k in values["feature_overrides"]):
                raise ValueError("Feature overrides must name declared input features, never the target or record IDs.")
        elif request.operation == "compare":
            values["level"] = "table"
            data.get_table(payload, values["table_id"])
        elif task_registry.task_for_scenario(request.scenario_id)["family"] == "record_retrieval":
            values["level"] = "row"
            if not values["record_id"] and not values["query"].strip():
                raise ValueError("Choose a catalog record or enter a query.")
        elif not values["query"].strip():
            raise ValueError("Enter a nonempty search question.")
        if values["record_id"]:
            data.get_record(payload, values["record_id"], values["table_id"])
        return RunRequest(**values)

    def _development(self, request: RunRequest, evaluation: dict, data_hash: str) -> dict:
        scenario_id, level = request.scenario_id, request.level
        if request.operation == "predict":
            try:
                fitted = prediction_module().model_manifest(task_registry.dataset_id(scenario_id))
            except (data.DataUnavailable, FileNotFoundError):
                return {}
            if not fitted.get("recipes") or fitted.get("split_identity") != evaluation.get("split", {}).get("identity"):
                return {}
            # The manifest loader verifies dataset, target, preparation, split,
            # fitting implementation and environment. Only development scores
            # enter selection; held-out metrics remain evaluation evidence.
            measurements = {}
            for rid, spec in fitted["recipes"].items():
                measurements[rid] = {"quality": spec["metrics"]["development"]["rmse"], "direction": "lower", "metric": "RMSE",
                                     "latency_p95_ms": spec["timings"]["warm_p95_ms"], "recipe_identity": spec["configuration"]}
            return {"recipes": measurements, "calibration_identity": calibration_identity(request, data_hash),
                    "scope": "Verified fitted pipeline development split; measured single-record cost excludes outer artifact validation and IPC.",
                    "split_identity": fitted["split_identity"], "dataset_id": task_registry.dataset_id(scenario_id)}
        if self.calibration_path.exists():
            stored = json.loads(self.calibration_path.read_text())
            entry = stored.get(f"{scenario_id}:{level}") or stored.get(f"{task_registry.dataset_id(scenario_id)}:{level}")
            if entry:
                return entry
        dev = evaluation.get("development_metrics", {})
        if dev:
            return {"recipes": dev, "scope": "Development split supplied by the prepared scenario artifact.",
                    "provenance": evaluation.get("metadata", {}), "level": level}
        return {}

    def _select(self, request: RunRequest, evaluation: dict, data_hash: str) -> tuple[list[str], dict]:
        if request.evaluation_mode == "exploration" and request.policy == "task_aware":
            selected, decision = self._select(request.model_copy(update={"policy": "fixed"}), {}, data_hash)
            available = {recipe["id"] for recipe in capabilities(task_registry.dataset_id(request.scenario_id)) if recipe["available"]}
            selected = [rid for rid in selected if rid in available][:1]
            if not selected:
                raise data.DataUnavailable("None of the requested recipes is installed.")
            decision.update(policy="task_aware", selected_recipe_ids=selected, evidence=None, fallback=True,
                            reason="Exploration withholds annotation-based quality. The first available requested recipe is a starter, not a measured recommendation.",
                            budget_verified=False)
            return selected, decision
        if request.operation == "search" and request.level == "workflow" and request.policy == "task_aware":
            operators, selected = [], []
            for level in ("table", "column", "cell"):
                chosen, decision = self._select(request.model_copy(update={"level": level}), evaluation, data_hash)
                operators.append({"level": level, "stage": level, "recipe_id": chosen[0], "recipe_ids": chosen, "decision": decision,
                                  "calibration_scope": "Global prepared candidate corpus for this representation level.",
                                  "live_scope": "All prepared tables" if level == "table" else "Columns/values within the discovered or explicitly bound table",
                                  "scope_transfer": level != "table"})
                for rid in chosen:
                    if rid not in selected:
                        selected.append(rid)
            return selected, {"policy": "task_aware", "selected_recipe_ids": selected, "requested_recipe_ids": request.recipe_ids,
                              "budget_ms": request.budget_ms, "operator_plan": operators,
                              "reason": "Select each operator independently using its declared development quality/cost profile; execute the resulting plan with explicit candidate restrictions.",
                              "budget_verified": all(op["decision"].get("budget_verified") for op in operators),
                              "fallback": any(op["decision"].get("fallback", False) for op in operators),
                              "budget_semantics": "The budget applies to each measured warm operator, not the sum of the workflow or an end-to-end SLA.",
                              "scope_warning": "Column/value profiles were measured globally. Applying them after table restriction is an explicit workload transfer, not a claim that the same quality or latency is guaranteed in every restricted scope."}
        registry = {r["id"]: r for r in capabilities(task_registry.dataset_id(request.scenario_id))}
        eligible = [r["id"] for r in registry.values() if request.operation in r["operations"]
                    and request.level in r.get("levels", []) and r["available"]]
        requested = request.recipe_ids or ([r for r in eligible if r != "e5"] if request.operation != "predict" else eligible)
        if not requested:
            raise data.DataUnavailable("No installed recipe supports this operation yet.")
        for rid in requested:
            if (rid not in registry or request.operation not in registry[rid]["operations"]
                    or request.level not in registry[rid].get("levels", [])):
                raise ValueError(f"Recipe {rid} does not support this operation and representation level.")
        selected = requested[:]
        selection = {"policy": request.policy, "selected_recipe_ids": selected, "requested_recipe_ids": requested,
                     "budget_ms": request.budget_ms, "reason": "Execute the explicitly selected recipes.", "evidence": None,
                     "budget_verified": False,
                     "budget_semantics": "Measured warm latency constraint for selection, not a hard real-time execution guarantee."}
        if request.policy == "task_aware":
            calibration = self._development(request, evaluation, data_hash)
            if calibration.get("calibration_identity") != calibration_identity(request, data_hash):
                calibration = {}
            if calibration.get("source", {}).get("source_hash") and calibration["source"]["source_hash"] != self._code["source_hash"]:
                calibration = {}
            measurements = calibration.get("recipes", {})
            feasible = []
            excluded = []
            for rid in requested:
                m = measurements.get(rid)
                if not registry[rid]["available"]:
                    excluded.append({"recipe_id": rid, "reason": "Unavailable."})
                elif not m:
                    excluded.append({"recipe_id": rid, "reason": "No development measurement for this workload."})
                else:
                    measured_identity = m.get("recipe_identity")
                    if request.operation == "predict" and measured_identity != registry[rid].get("metadata", {}).get("configuration"):
                        excluded.append({"recipe_id": rid, "reason": "The measured fitted pipeline differs from the available recipe."})
                        continue
                    if measured_identity and request.operation != "predict" and measured_identity != retrieval.recipe_metadata(rid):
                        excluded.append({"recipe_id": rid, "reason": "The measured recipe identity differs from the installed recipe; recalibration is required."})
                        continue
                    latency = m.get("latency_p95_ms", m.get("latency_ms"))
                    quality = m.get("quality", m.get("map", m.get("rmse")))
                    if quality is None or latency is None:
                        excluded.append({"recipe_id": rid, "reason": "Incomplete development quality/cost evidence."})
                    elif request.budget_ms is not None and latency > request.budget_ms:
                        excluded.append({"recipe_id": rid, "reason": "Measured warm latency exceeds selected budget."})
                    else:
                        direction = m.get("direction", "lower" if "rmse" in m else "higher")
                        feasible.append((float(quality) if direction == "lower" else -float(quality), float(latency), rid))
            if feasible:
                selected = [min(feasible)[2]]
                selection.update(reason="Best measured development quality among available recipes within the declared warm-latency budget.",
                                 evidence=calibration, excluded=excluded, budget_verified=request.budget_ms is not None)
            elif measurements and request.budget_ms is not None:
                raise ValueError("No measured recipe satisfies this budget. Increase it or choose an explicit fixed comparison.")
            else:
                available = [rid for rid in requested if registry[rid]["available"]]
                if not available:
                    raise data.DataUnavailable("None of the requested recipes is installed.")
                selected = [available[0]]
                selection.update(reason="No compatible development quality/cost evidence exists. Explicit deterministic fallback to the first available requested recipe; this is not a measured recommendation.",
                                 evidence=None, fallback=True, excluded=excluded)
        selection["selected_recipe_ids"] = selected
        return selected, selection

    def _identities(self, recipe_ids: list[str], operation: str, dataset_id: str | None = None) -> dict:
        if operation == "predict":
            specs = {r["id"]: r for r in capabilities(dataset_id) if r["kind"] == "predictor"}
            return {rid: specs[rid] for rid in recipe_ids}
        return {rid: retrieval.recipe_metadata(rid) for rid in recipe_ids}

    def submit(self, request: RunRequest, wait: bool = False, force: bool = False, replay_of: str | None = None) -> dict:
        start = time.perf_counter()
        with self._event_lock:
            if self._closed:
                raise data.DataUnavailable("Studio is shutting down; new runs are not accepted.")
            if len(self.events) >= 16:
                raise data.DataUnavailable("The bounded local job queue is full. Wait for or cancel a pending run.")
        self._assert_runtime_unchanged()
        task = task_registry.task_for_scenario(request.scenario_id)
        execution_identity = task_registry.execution_identity(request.scenario_id)
        payload = copy.deepcopy(self.data_loader(request.scenario_id))
        request = self._normalize(request, payload)
        evaluation = ({"available": False, "reason": "Exploration withholds task annotations and quality metrics."}
                      if request.evaluation_mode == "exploration" else copy.deepcopy(self.evaluation_loader(request.scenario_id)))
        evaluation = evaluation_for_request(request, evaluation)
        data_hash = retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})
        recipe_ids, selection = self._select(request, evaluation, data_hash)
        identities = self._identities(recipe_ids, request.operation, task_registry.dataset_id(request.scenario_id))
        content = {"request": request.model_dump(), "data_hash": data_hash, "recipe_identity": identities,
                   "studio": _studio_content_identity(self._code), "benchmark": _benchmark_content_identity(self._benchmark),
                   "evaluation_hash": retrieval.digest(evaluation), "selection": selection,
                   "execution_identity": execution_identity}
        cache_key = retrieval.digest(content)
        if replay_of:
            original = self.store.get(replay_of)
            if original is None:
                raise KeyError(replay_of)
            if original["provenance"].get("execution_identity", execution_identity) != execution_identity:
                raise ReplayConflict("Replay task or dataset protocol differs from the recorded run.")
            if original["provenance"]["data_hash"] != data_hash or original["provenance"]["recipe_identity"] != identities:
                raise ReplayConflict("Replay inputs or recipe artifacts have changed. Export the original manifest or start a new run explicitly.")
            original_benchmark = original["provenance"]["benchmark"]
            if "source_hash" not in original_benchmark:
                raise ReplayConflict("This legacy trace predates component source fingerprints. Replay it in its original archived checkout or start a new run explicitly.")
            if (original["provenance"]["studio"]["source_hash"] != self._code["source_hash"]
                    or _benchmark_content_identity(original_benchmark) != _benchmark_content_identity(self._benchmark)):
                raise ReplayConflict("Replay source code differs from the recorded run. Restore the recorded source content or start a new run explicitly.")
            if original["provenance"].get("evaluation_hash") != retrieval.digest(evaluation):
                raise ReplayConflict("Replay annotations or development evidence differ from the recorded run. Restore the original evaluation artifact or start a new run explicitly.")
            if original.get("selection") != selection:
                raise ReplayConflict("Replay selection or development calibration changed. Restore the recorded selection evidence or start a new run explicitly.")
            original_code = original["provenance"]["studio"]
            for key in ("specification_hash", "runtime"):
                if key in original_code and original_code[key] != self._code[key]:
                    raise ReplayConflict("Replay runtime or pinned configuration differs from the recorded run.")
        run = {
            "schema_version": "1.2", "id": uuid.uuid4().hex, "scenario_id": request.scenario_id, "executor_pid": os.getpid(),
            "task_id": task["id"], "task_family": task["family"], "dataset_id": task_registry.dataset_id(request.scenario_id),
            "operation": request.operation, "created_at": now(), "status": "queued", "execution": "computed",
            "progress": {"phase": "queued", "completed": 0, "total": len(selection.get("operator_plan", recipe_ids))}, "request": request.model_dump(),
            "results": [], "outcome": {}, "evidence": {}, "selection": selection, "errors": [], "warnings": [],
            "provenance": {"studio": copy.deepcopy(self._code), "benchmark": copy.deepcopy(self._benchmark), "data": payload.get("metadata", {}),
                           "data_hash": data_hash, "recipe_identity": identities, "content_hash": cache_key,
                           "evaluation_hash": retrieval.digest(evaluation), "execution_identity": execution_identity},
            "timings": {"total_ms": 0, "phases": {"prepare_ms": (time.perf_counter() - start) * 1000}},
            "cached_from": None, "replay_of": replay_of,
        }
        if request.evaluation_mode == "exploration":
            run["warnings"].append("Exploration: task annotations and quality metrics are withheld. Rankings are candidates to inspect, not validated recommendations. Exact structural witnesses remain inspectable.")
        if not force:
            cached = self.store.cached(cache_key)
            if cached and not cached.get("errors"):
                for key in ("results", "outcome", "evidence", "warnings"):
                    run[key] = copy.deepcopy(cached[key])
                run.update(status="completed", execution="cached", cached_from=cached["id"])
                run["progress"].update(phase="completed", completed=run["progress"]["total"])
                run["timings"].update(total_ms=(time.perf_counter() - start) * 1000, original_compute=cached["timings"])
                self._assert_runtime_unchanged()
                self.store.save(run, cache_key)
                return run
        event = threading.Event()
        with self._event_lock:
            if self._closed:
                raise data.DataUnavailable("Studio is shutting down; new runs are not accepted.")
            if len(self.events) >= 16:
                raise data.DataUnavailable("The bounded local job queue is full. Wait for or cancel a pending run.")
            self.events[run["id"]] = event
            try:
                self.store.save(run, cache_key)
                if not wait:
                    self.executor.submit(self._compute, run, request, payload, evaluation, recipe_ids, event, cache_key)
            except BaseException:
                self.events.pop(run["id"], None)
                raise
        if wait:
            self._compute(run, request, payload, evaluation, recipe_ids, event, cache_key)
            return self.store.get(run["id"])
        return run

    def _check_cancel(self, event):
        if event.is_set():
            raise Cancelled("Run cancelled. An in-flight worker may finish its current bounded encoding call before releasing resources.")

    def _assert_contract_unchanged(self, run):
        try:
            observed = task_registry.execution_identity(run["scenario_id"])
        except (ValueError, KeyError, OSError) as exc:
            raise ReplayConflict("The selected task or dataset is no longer available.") from exc
        if observed != run["provenance"]["execution_identity"]:
            raise ReplayConflict("The selected task or dataset protocol changed during execution.")
        recipes = run["provenance"]["recipe_identity"]
        if self._identities(list(recipes), run["operation"], run["dataset_id"]) != recipes:
            raise ReplayConflict("A selected recipe artifact changed during execution.")

    def _compute(self, run, request, payload, evaluation, recipe_ids, event, cache_key):
        start = time.perf_counter()
        try:
            self._check_cancel(event)
            self._assert_runtime_unchanged()
            self._assert_contract_unchanged(run)
            run["status"] = "running"
            run["progress"]["phase"] = "preparing inputs"
            self.store.save(run, cache_key)
            for index, rid in enumerate(recipe_ids):
                plan = run["selection"].get("operator_plan")
                if plan and index > 0:
                    break
                self._check_cancel(event)
                run["progress"].update(phase=f"executing {rid}", completed=index)
                self.store.save(run, cache_key)
                try:
                    if plan:
                        results, evidence = self._planned_workflow(request, payload, evaluation, plan, event, run, cache_key)
                    elif request.operation == "search":
                        results, evidence = self._search(request, payload, evaluation, rid, event)
                    elif request.operation == "compare":
                        results, evidence = self._compare(request, payload, rid)
                    else:
                        results, evidence = self._predict(request, payload, rid)
                    self._check_cancel(event)
                    for item in results:
                        if item.get("status") == "failed":
                            message = item.get("error") or item.get("metadata", {}).get("reason", "Recipe execution failed.")
                            item["error"] = message
                            if not plan:
                                run["errors"].append({"recipe_id": item.get("recipe_id", rid), "level": item.get("level"), "message": message})
                    run["results"].extend(results)
                    if plan:
                        run["errors"].extend(evidence.pop("_errors", []))
                        run["evidence"].update(evidence)
                    else:
                        run["evidence"][rid] = evidence
                except Cancelled:
                    raise
                except Exception as exc:
                    run["errors"].append({"recipe_id": rid, "message": str(exc)})
                    run["results"].append({"recipe_id": rid, "label": rid, "kind": request.operation,
                                           "status": "failed", "error": str(exc), "duration_ms": None, "metadata": {}})
                self._check_cancel(event)
                if not plan:
                    run["progress"]["completed"] = index + 1
                self.store.save(run, cache_key)
            self._assert_runtime_unchanged()
            self._assert_contract_unchanged(run)
            success = [r for r in run["results"] if r.get("status") == "completed"]
            run["status"] = "completed" if success else "failed"
            run["progress"]["phase"] = run["status"]
            if run["errors"] and success:
                run["warnings"].append("Some requested recipes failed; results and metrics cover only the explicitly completed recipes.")
            run["outcome"] = self._outcome(request, success)
            run["evidence"]["accounting"] = {"attempted_recipes": len(recipe_ids), "completed_recipes": len({r["recipe_id"] for r in success}),
                                              "failed_recipes": len({e.get("recipe_id") for e in run["errors"]}),
                                              "attempted_operators": run["progress"]["total"], "completed_operators": len(success),
                                              "scope": "This run, not benchmark-wide success rates."}
            if request.budget_ms is not None:
                exceeded = [r["recipe_id"] for r in success if r.get("duration_ms", 0) > request.budget_ms]
                if exceeded:
                    run["warnings"].append("Observed execution exceeded the selected warm-latency budget for: " + ", ".join(sorted(set(exceeded))) + ". Index construction/cold starts are included in this observation.")
            if run.get("replay_of") and success:
                original = self.store.get(run["replay_of"])
                run["evidence"]["replay"] = {"original_run": run["replay_of"], "task_outputs_equal": self._signature(original) == self._signature(run),
                                                "comparison": "Stable ranked IDs/scores rounded to 6 decimals, predictions, equality, and witness results; timings excluded."}
        except Cancelled as exc:
            run["status"] = "cancelled"
            run["progress"]["phase"] = "cancelled"
            run["warnings"].append(str(exc))
        except ReplayConflict as exc:
            run["status"] = "failed"
            run["progress"]["phase"] = "runtime changed"
            run["errors"].append({"message": str(exc)})
            run["provenance"]["execution_integrity"] = {"verified": False, "reason": str(exc)}
            run["warnings"].append("Partial outputs are not valid reproducible evidence and cannot be reused from the run cache.")
        except Exception as exc:
            run["status"] = "failed"
            run["progress"]["phase"] = "failed"
            run["errors"].append({"message": str(exc)})
        finally:
            run["timings"]["total_ms"] = (time.perf_counter() - start) * 1000 + run["timings"]["phases"].get("prepare_ms", 0)
            try:
                self.store.save(run, cache_key)
            finally:
                with self._idle:
                    self.events.pop(run["id"], None)
                    self._idle.notify_all()

    def _search(self, request, payload, evaluation, recipe_id, event):
        family = task_registry.task_for_scenario(request.scenario_id)["family"]
        level = "row" if family == "record_retrieval" else request.level
        query = request.query.strip()
        if not query and request.record_id:
            table, record = data.get_record(payload, request.record_id, request.table_id)
            query = retrieval.row_text(record, table, request.serialization)
        query_id = request.record_id if family == "record_retrieval" and not request.query else request.example_id
        if family == "analytics" and query_id:
            example = next((e for e in payload.get("examples", []) if str(e.get("id")) == query_id), None)
            if example is None or example.get("query", "").strip() != query:
                query_id = None
        if family == "analytics" and not query_id:
            exact_queries = [q for q in evaluation.get("queries", []) if q.get("query", "").strip() == query]
            if len(exact_queries) == 1:
                query_id = str(exact_queries[0]["id"])
        if family == "analytics" and request.evaluation_query_id:
            annotated = next((q for q in evaluation.get("queries", []) if str(q.get("id")) == request.evaluation_query_id), None)
            query_id = request.evaluation_query_id if annotated and annotated.get("query", "").strip() == query else None
        results, evidence = [], {"inputs": [], "stages": [], "labels": []}
        selected_table = request.table_id
        stages = ["table", "column", "cell"] if level == "workflow" else [level]
        for stage in stages:
            self._check_cancel(event)
            objects, scope = retrieval.candidates(payload, stage, selected_table if stage != "table" else None,
                                                   request.serialization, request.record_id if stage == "row" else None, request.candidate_scope)
            stage_query = request.phrase or query if stage in {"column", "cell"} else query
            result, inputs = retrieval.rank(objects, stage_query, recipe_id, request.k, artifact_root=self.artifact_root)
            result["level"] = stage
            result["candidate_scope"] = scope
            label_query = None if request.phrase and stage in {"column", "cell"} else query_id
            label_info = retrieval.evaluate_ranking(result, evaluation, label_query, stage, request.k)
            if request.phrase and stage in {"column", "cell"}:
                label_info["reason"] = "The selected/edited phrase has no separately verified phrase-specific labels; full-question labels are not applied silently."
            results.append(result)
            evidence["inputs"].append(dict(inputs, level=stage))
            evidence["stages"].append(scope)
            evidence["labels"].append(dict(label_info, level=stage))
            if level == "workflow" and stage == "table" and not selected_table:
                selected_table = result["ranked_items"][0]["table_id"]
                evidence["workflow_restriction"] = {"selected_table_id": selected_table, "rule": "Top-ranked table from this recipe; downstream column and value candidates are restricted to that table.",
                                                     "limitation": "An upstream table miss can prevent downstream recovery; stagewise metrics remain visible."}
        evidence["serving_independence"] = "Candidates and scores were constructed only from source table content; annotations are applied after ranking. Gold values are never inserted into the serving index."
        return results, evidence

    def _planned_workflow(self, request, payload, evaluation, plan, event, run, cache_key):
        results, evidence = [], {"_errors": [], "workflow": {"operator_plan": plan}}
        selected_table = request.table_id
        binding_rule = "Declared table binding supplied by the user or selected example." if selected_table else "Top-ranked table returned by the selected discovery operator."
        for position, operator in enumerate(plan):
            self._check_cancel(event)
            level, rid = operator["level"], operator["recipe_ids"][0]
            run["progress"].update(phase=f"{level} with {rid}", completed=position)
            self.store.save(run, cache_key)
            stage_request = request.model_copy(update={"level": level, "table_id": selected_table if level != "table" else None,
                                                        "recipe_ids": [rid], "policy": "fixed"})
            try:
                stage_results, stage_evidence = self._search(stage_request, payload, evaluation, rid, event)
                results.extend(stage_results)
                target = evidence.setdefault(rid, {"inputs": [], "stages": [], "labels": []})
                for key in ("inputs", "stages", "labels"):
                    target[key].extend(stage_evidence.get(key, []))
                if level == "table" and not selected_table:
                    selected_table = stage_results[0]["ranked_items"][0]["table_id"]
                evidence["workflow"].update(selected_table_id=selected_table, binding_rule=binding_rule,
                                             column_value_dependency="Column and value rankings share the selected table; a column ranking does not silently prune the value candidates.",
                                             calibration_transfer="Global level-specific development measurements are applied to the explicitly restricted live scope; no scope-invariant quality claim is made.")
            except Cancelled:
                raise
            except Exception as exc:
                error = {"recipe_id": rid, "level": level, "message": str(exc)}
                evidence["_errors"].append(error)
                results.append({"recipe_id": rid, "label": rid, "level": level, "kind": "retrieval", "status": "failed", "error": str(exc), "metadata": {}})
                if level == "table" and not selected_table:
                    evidence["workflow"]["stopped_reason"] = "Discovery failed and no explicit table binding was supplied; downstream operators were not executed."
                    break
            run["progress"]["completed"] = position + 1
        return results, evidence

    def _compare(self, request, payload, recipe_id):
        start = time.perf_counter()
        source = data.get_table(payload, request.table_id)
        v = transforms.variants(source, request.seed, request.column_id)
        anchor, positive, negative = v["anchor"], v["positive"], v["negative"]
        after, info = transforms.apply(anchor, request.transformation, request.seed, request.column_id)
        witness = transforms.witness_comparison(anchor, after, request.witness.model_dump() if request.witness else None)
        texts = [retrieval.table_text(t, request.serialization) for t in (anchor, positive, negative, after)]
        if recipe_id == "exact":
            positive_score = float(transforms.canonical(anchor) == transforms.canonical(positive))
            negative_score = float(transforms.canonical(anchor) == transforms.canonical(negative))
            selected_score = float(transforms.canonical(anchor) == transforms.canonical(after))
            metadata = {"recipe": retrieval.recipe_metadata(recipe_id), "interpretation": "Binary exact equality, not cosine similarity or a learned model."}
        elif recipe_id == "tfidf":
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            matrix = vectorizer.fit_transform(texts)
            scores = (matrix[0] @ matrix.T).toarray()[0]
            positive_score, negative_score, selected_score = map(float, scores[1:])
            metadata = {"recipe": retrieval.recipe_metadata(recipe_id), "fit_scope": "These four declared structural comparison inputs only."}
        elif recipe_id == "tarte":
            from workers.structural import encode_tables
            vectors, records = [], []
            for name, table in zip(("anchor", "reordered", "shuffled", "selected"), (anchor, positive, negative, after)):
                col_ids = [c["id"] for c in data.columns(table)]
                rows = [{c: row["values"].get(c) for c in col_ids} for row in table["rows"]]
                encoded = encode_tables([rows], columns=col_ids, recipe_id="tarte")
                vectors.append(np.asarray(encoded["embeddings"], dtype=np.float32)[0])
                records.append({"variant": name, "columns": col_ids, "rows": rows, "metadata": encoded["metadata"]})
            matrix = np.asarray(vectors, dtype=np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            scores = matrix[0] @ matrix.T
            positive_score, negative_score, selected_score = map(float, scores[1:])
            metadata = {"recipe": retrieval.recipe_metadata(recipe_id), "input_type": "Typed table graph preparation", "variants": records,
                        "column_order_policy": "Each variant encoded separately with its own displayed column order; adapter does not canonicalize away the column perturbation."}
        else:
            from workers.encoders import encode_texts
            encoded = encode_texts(texts, recipe_id=recipe_id, role="document")
            matrix = np.asarray(encoded["embeddings"], dtype=np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            scores = matrix[0] @ matrix.T
            positive_score, negative_score, selected_score = map(float, scores[1:])
            metadata = encoded["metadata"]
        margin = positive_score - negative_score
        result = {"recipe_id": recipe_id, "label": retrieval.recipe_metadata(recipe_id).get("label", recipe_id), "kind": "structure",
                  "status": "completed", "duration_ms": (time.perf_counter() - start) * 1000,
                  "metadata": metadata, "similarities": {"original": 1.0, "reordered": positive_score, "shuffled": negative_score},
                  "selected_similarity": selected_score, "triplet_margin": margin, "triplet_pass": margin > 0,
                  "tie": margin == 0, "exact": {"relation_equal": transforms.canonical(anchor) == transforms.canonical(after),
                                                "column_multisets_equal": transforms.column_multisets(anchor) == transforms.column_multisets(after)},
                  "before": anchor, "after": after, "witness": witness, "transformation": info}
        evidence = {"inputs": [{"variant": name, "serialized_text": text} for name, text in zip(("anchor", "reordered", "shuffled", "selected"), texts)],
                    "sample_rule": anchor["sample_rule"], "sample_row_ids": anchor["sample_row_ids"], "source_row_count": anchor["source_row_count"],
                    "positive_transformation": v["positive_transformation"], "negative_transformation": v["negative_transformation"],
                    "definitions": {"triplet_pass": "Strict within-recipe positive similarity > negative similarity; ties fail.",
                                    "witness": "One query consequence, not proof of relation equality.",
                                    "exact_control": "Typed multiset equality preserves duplicate multiplicity and stable column identity."}}
        if recipe_id == "tarte":
            evidence["inputs"] = [{"variant": item["variant"], "columns": item["columns"], "rows": item["rows"], "input_type": "structured table"} for item in metadata["variants"]]
        return [result], evidence

    def _predict(self, request, payload, recipe_id):
        start = time.perf_counter()
        result = prediction_module().predict(request.record_id, [recipe_id], feature_overrides=request.feature_overrides,
                                             dataset_id=task_registry.dataset_id(request.scenario_id))
        if isinstance(result, dict):
            result = result.get("results", [result])
        for item in result:
            item.setdefault("recipe_id", recipe_id)
            item.setdefault("label", recipe_id)
            item.setdefault("kind", "prediction")
            item.setdefault("status", "completed")
            item.setdefault("metadata", {})
            item.setdefault("duration_ms", (time.perf_counter() - start) * 1000)
            item.setdefault("unit", payload.get("metadata", {}).get("unit", "target units"))
            if item.get("status") == "completed" and (not isinstance(item.get("prediction"), (int, float)) or not np.isfinite(item["prediction"])):
                item.update(status="failed", error="Predictor returned a missing or non-finite numeric result.")
            item["what_if"] = bool(request.feature_overrides)
            if item["what_if"]:
                item["actual"] = None
                item["error"] = None
                item["absolute_error"] = None
            if request.evaluation_mode == "exploration":
                for key in ("actual", "error", "absolute_error", "metrics", "error_distribution"):
                    item[key] = None
        _, row = data.get_record(payload, request.record_id, request.table_id)
        inputs = dict(row["values"], **request.feature_overrides)
        return result, {"inputs": inputs, "target_excluded": True, "record_id": request.record_id,
                        "feature_overrides": request.feature_overrides, "what_if": bool(request.feature_overrides),
                        "evaluation_scope": "Aggregate held-out metrics belong to the frozen fitted pipeline and split; edited records are never added to them.",
                        "pipeline_distinction": "Native predictor performance measures the full predictor, not quality of extracted embeddings."}

    @staticmethod
    def _outcome(request, results):
        if not results:
            return {"title": "No recipe completed", "summary": "Inspect the explicit errors; no model result was substituted."}
        if request.evaluation_mode == "exploration" and request.operation != "compare":
            return {"title": "Explore the candidate results",
                    "summary": "Task labels and quality metrics are withheld. Inspect these results and define the judgments needed to evaluate your use case.",
                    "completed_results": len(results), "evaluation_mode": "exploration"}
        if request.operation == "search":
            return {"title": "Inspect the ranked evidence", "summary": "Compare real candidate records and source coordinates. Similarity is not a probability or an identity guarantee.",
                    "completed_results": len(results), "levels": sorted(set(r["level"] for r in results))}
        if request.operation == "compare":
            exact = results[0]["exact"]
            witness = results[0].get("witness")
            changed = bool(witness and witness["before_count"] != witness["after_count"])
            return {"title": "Relationships changed" if not exact["relation_equal"] else "The records are preserved",
                    "summary": "The same column value collections can encode different relationships. A single unchanged count does not prove equivalent tables.",
                    "relation_equal": exact["relation_equal"], "witness_changed": changed}
        return {"title": "What-if prediction: actual value unknown" if request.feature_overrides else "Compare one record and the held-out set",
                "summary": "An individual win does not establish overall accuracy. Inspect split, input, fitted artifact, and aggregate error evidence.",
                "what_if": bool(request.feature_overrides)}

    @staticmethod
    def _signature(run):
        if not run:
            return None
        signature = []
        for result in run.get("results", []):
            if result.get("status") != "completed":
                continue
            item = {"recipe_id": result["recipe_id"], "level": result.get("level"), "kind": result.get("kind")}
            if result.get("ranked_items") is not None:
                item["ranked"] = [(r["id"], round(r["score"], 6)) for r in result["ranked_items"]]
            if "prediction" in result:
                item["prediction"] = round(result["prediction"], 6)
            for key in ("exact", "witness", "triplet_pass"):
                if key in result:
                    item[key] = result[key]
            signature.append(item)
        return signature

    def cancel(self, run_id: str) -> dict:
        with self._event_lock:
            event = self.events.get(run_id)
            if event:
                event.set()
        return self.store.request_cancellation(run_id, active=bool(event))

    def replay(self, run_id: str, wait: bool = False) -> dict:
        original = self.store.get(run_id)
        if original is None:
            raise KeyError(run_id)
        return self.submit(RunRequest(**original["request"]), wait=wait, force=True, replay_of=run_id)
