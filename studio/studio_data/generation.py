"""Bounded, deterministic construction and immutable publication of examples."""

from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Literal

from pydantic import Field

from . import record_import, registry, store
from .contracts import Contract, DatasetPackage, ScenarioTemplate

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "workers/generation_worker.py"
LOCK = ROOT / "requirements-generation.lock"
MAX_OUTPUT_BYTES = 4_000_000
WORKER_TIMEOUT = 30
_CALL_LOCK = threading.Lock()
_STATE_LOCK = threading.RLock()
_ACTIVE = set()
_STOPPING = False
_EPOCH = 0
SPLITS = ("train", "valid", "test")
FIELDS = ("title", "brand", "model", "color", "capacity", "price")
LIMITATIONS = [
    "Constructed examples test this template's assumptions; they do not establish suitability for real data.",
    "Different entities can have identical visible attributes. No single field is a guaranteed identity key.",
    "Candidates are restricted to the query's latent partition and the other source; combined-corpus search is unsupported.",
    "Unmatched queries are retained but unscored for recall/MRR. Nearest-neighbor ranking is not a no-match classifier.",
    "This generator is not fitted to private data and provides no privacy or representativeness guarantee.",
]


class GenerationSpec(Contract):
    template_id: Literal["product-identity-v1"] = "product-identity-v1"
    title: str = Field(default="Controlled product matching", min_length=1, max_length=120)
    entity_count: int = Field(default=100, ge=20, le=200, strict=True)
    seed: int = Field(default=19, ge=0, le=2147483647, strict=True)
    missing_brand_rate: float = Field(default=.15, ge=0, le=1)
    format_variation: float = Field(default=.3, ge=0, le=1)
    typo_rate: float = Field(default=.05, ge=0, le=.5)
    label_policy: Literal["preserves", "invalidates"] = "preserves"


def generation_python():
    return Path(os.environ.get("TEMBED_GENERATION_PYTHON", ROOT / ".venv-generation/bin/python")).expanduser().absolute()


def allow_generations():
    global _STOPPING
    with _STATE_LOCK:
        _STOPPING = False


def stop_generations(*, closing=True):
    """Cancel active generation and publication, including non-HTTP callers."""
    global _STOPPING, _EPOCH
    with _STATE_LOCK:
        _STOPPING = closing
        _EPOCH += 1
        processes = list(_ACTIVE)
    for process in processes:
        _terminate(process)


def _terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)


def _check_running(epoch=None):
    with _STATE_LOCK:
        if _STOPPING or epoch is not None and epoch != _EPOCH:
            raise RuntimeError("Generation was cancelled or the service is shutting down.")
        return _EPOCH


def _worker(spec=None, *, timeout=WORKER_TIMEOUT):
    python = generation_python()
    if not python.is_file():
        raise RuntimeError("Optional generation environment is missing. Run python3 scripts/studio.py setup --generation.")
    epoch = _check_running()
    with tempfile.TemporaryDirectory(prefix="tembed-generation-") as directory:
        directory = Path(directory)
        input_path, output_path, error_path = [directory / name for name in ("input.json", "output.json", "error.txt")]
        input_path.write_text(json.dumps(spec or {}, allow_nan=False))
        with input_path.open("rb") as stdin, output_path.open("wb") as stdout, error_path.open("wb") as stderr:
            with _STATE_LOCK:
                _check_running(epoch)
                process = subprocess.Popen([str(python), str(WORKER)] + (["--probe"] if spec is None else []),
                                           stdin=stdin, stdout=stdout, stderr=stderr, cwd=ROOT,
                                           env={**os.environ, "PYTHONNOUSERSITE": "1"})
                _ACTIVE.add(process)
            try:
                deadline = time.monotonic() + timeout
                while process.poll() is None:
                    _check_running(epoch)
                    if time.monotonic() > deadline:
                        raise RuntimeError("Generation exceeded its execution deadline.")
                    if output_path.stat().st_size > MAX_OUTPUT_BYTES or error_path.stat().st_size > 65536:
                        raise RuntimeError("Generation worker exceeded its output limit.")
                    time.sleep(.02)
                _check_running(epoch)
                if output_path.stat().st_size > MAX_OUTPUT_BYTES or error_path.stat().st_size > 65536:
                    raise RuntimeError("Generation worker exceeded its output limit.")
                if process.returncode:
                    raise RuntimeError("Generation worker failed: " + error_path.read_text(errors="replace")[:2000].strip())
                return json.loads(output_path.read_text())
            finally:
                _terminate(process)
                with _STATE_LOCK:
                    _ACTIVE.discard(process)


def generation_capabilities():
    available, reason, runtime = False, None, None
    if _CALL_LOCK.acquire(blocking=False):
        try:
            runtime = _worker(timeout=5)
            available = True
        except (RuntimeError, OSError, ValueError) as exc:
            reason = str(exc)
        finally:
            _CALL_LOCK.release()
    else:
        reason = "The local generator is busy; retry after the current operation completes."
    return {"available": available, "reason": reason,
            "setup_command": "python3 scripts/studio.py setup --generation",
            "adapter": {"id": "mimesis", "version": "22.2.0", "license": "MIT", "runtime": runtime},
            "templates": [{"id": "product-identity-v1", "title": "Two-source product identity",
                           "description": "Construct related records, difficult near-matches and explicit unmatched queries.",
                           "bounds": {"entity_count": [20, 200], "seed": [0, 2147483647], "missing_brand_rate": [0, 1],
                                      "format_variation": [0, 1], "typo_rate": [0, .5]},
                           "default_spec": GenerationSpec().model_dump(mode="json")}],
            "limits": {"worker_seconds": WORKER_TIMEOUT, "worker_output_bytes": MAX_OUTPUT_BYTES,
                       "concurrent_generations": 1}, "limitations": LIMITATIONS}


def _csv(headers, values):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(values)
    return stream.getvalue()


def _validate_oracle(raw, spec):
    """Check worker structure, membership and complete eligible truth independently."""
    if raw["spec"] != spec or raw["runtime"]["version"] != "22.2.0":
        raise ValueError("Generation worker returned a different specification or provider version.")
    oracle, rows = raw["oracle"], raw["rows"]
    mapping = oracle["record_entities"]
    if oracle["id"] != "latent-entity-equality-v1" or oracle["labels_valid"] != (spec["label_policy"] == "preserves"):
        raise ValueError("Generation oracle or label policy differs from the specification.")
    n, unmatched = spec["entity_count"], max(2, spec["entity_count"] // 10)
    ids, side_entities = set(), {}
    for side in ("A", "B"):
        if len(rows[side]) != n - unmatched:
            raise ValueError("Generated row count differs from the declared entity membership.")
        side_entities[side] = set()
        for row in rows[side]:
            rid = side + "_" + row["id"]
            if rid in ids or row["partition"] not in SPLITS or set(row["values"]) != set(FIELDS):
                raise ValueError("Generated IDs, partitions or feature schema are invalid.")
            ids.add(rid)
            entity = mapping[rid]
            if entity in side_entities[side] or oracle["entity_partitions"][entity] != row["partition"]:
                raise ValueError("Generated entity membership or partition is inconsistent.")
            side_entities[side].add(entity)
            text = json.dumps(row["values"])
            if row["id"] in text or entity in text:
                raise ValueError("Private identity leaked into generated model features.")
    if set(mapping) != ids or len(set(mapping.values())) != n or len(side_entities["A"] & side_entities["B"]) != n - 2 * unmatched:
        raise ValueError("Generated identity oracle does not cover the declared population.")
    expected_cases = {split: ["A_" + row["id"] for row in rows["A"] if row["partition"] == split] for split in SPLITS}
    if expected_cases != raw["base_case_ids"]:
        raise ValueError("Generated case lists differ from the source IDs and partitions.")
    expected_unmatched = {split: [rid for rid in cases if mapping[rid] not in side_entities["B"]]
                          for split, cases in expected_cases.items()}
    if expected_unmatched != raw["unmatched_case_ids"]:
        raise ValueError("Generated unmatched cases differ from the oracle.")
    pairs = []
    for left in rows["A"]:
        for right in rows["B"]:
            if left["partition"] == right["partition"]:
                pairs.append([left["id"], right["id"], int(mapping["A_" + left["id"]] == mapping["B_" + right["id"]]), left["partition"]])
    if len(pairs) > record_import.MAX_PAIRS:
        raise ValueError("Constructed pair universe exceeds the validated label limit.")
    return pairs


def _build(value):
    spec = value if isinstance(value, GenerationSpec) else GenerationSpec.model_validate(value)
    resolved = spec.model_dump(mode="json")
    started = time.monotonic()
    raw = _worker(resolved)
    pairs = _validate_oracle(raw, resolved)
    valid_labels = spec.label_policy == "preserves"
    code_hash = store.sha256(Path(__file__))
    lock_hash = store.sha256(LOCK)
    fingerprint = store.canonical_hash({"spec": resolved, "output": raw, "normalizer": code_hash,
                                        "lock": lock_hash, "task": registry.get_task("record-retrieval")})
    identifier = "synthetic-" + fingerprint[:20]
    sources = {}
    for side in ("A", "B"):
        sources[side] = {"name": "Constructed source " + side, "filename": "constructed-" + side.lower() + ".csv",
                         "id_column": "record_id", "csv_text": _csv(["record_id", *FIELDS],
                         ([row["id"], *[row["values"][field] for field in FIELDS]] for row in raw["rows"][side]))}
    imported = record_import.RecordImportSpec(title=spec.title, dataset_id=identifier,
                 left=sources["A"], right=sources["B"],
                 fields=[{"id": field, "name": field.title(), "left_column": field, "right_column": field} for field in FIELDS],
                 labels={"csv_text": _csv(["left_id", "right_id", "label", "split"], pairs), "split_column": "split"} if valid_labels else None,
                 require_entity_disjoint=True)
    built = record_import.build_record_payloads(imported)
    serving, evaluation, preview = built["serving"], built["evaluation"], built["preview"]
    partitions = {side + "_" + row["id"]: row["partition"] for side in ("A", "B") for row in raw["rows"][side]}
    for row in serving["tables"][0]["rows"] + serving["records"]:
        row["partition"] = partitions[row["id"]]
    for side in ("left", "right"):
        for row in preview["preview"][side]:
            row["partition"] = partitions[row["id"]]
    positives = sum(pair[2] for pair in pairs) if valid_labels else 0
    coverage = {"policy": "complete_oracle_within_partition" if valid_labels else "invalidated",
                "labels_complete": valid_labels, "known_pairs": len(pairs) if valid_labels else 0,
                "possible_cross_source_pairs": len(pairs), "unknown_pairs": 0 if valid_labels else len(pairs),
                "positive_pairs": positives, "negative_pairs": len(pairs) - positives if valid_labels else 0,
                "judged_fraction": 1 if valid_labels else 0,
                "excluded_cross_partition_pairs": len(raw["rows"]["A"]) * len(raw["rows"]["B"]) - len(pairs),
                "split_counts": dict(Counter(pair[3] for pair in pairs)) if valid_labels else {},
                "unmatched_left_queries": sum(map(len, raw["unmatched_case_ids"].values())),
                "unmatched_quality_policy": "Retained but unscored; no-match classification is outside this task."}
    split_audit = {"entity_disjoint": True, "candidate_partition_isolated": True,
                   "scope": "Latent entities split 60/20/20 before rendering, stratified by source membership; both query and candidates stay in their partition.",
                   "query_counts": {split: len(ids) for split, ids in raw["base_case_ids"].items()}}
    lineage = {"family_id": store.canonical_hash({"worker_family": raw["family_id"], "normalizer": code_hash, "lock": lock_hash}),
               "template_id": spec.template_id, "template_version": "1", "spec": resolved,
               "origin": "synthetic_constructed", "label_origin": "oracle" if valid_labels else "unknown",
               "oracle_id": "latent-entity-equality-v1", "label_policy": spec.label_policy,
               "candidate_policy": "same_partition_cross_source", "base_case_ids": raw["base_case_ids"],
               "unmatched_case_ids": raw["unmatched_case_ids"], "runtime": raw["runtime"],
               "dependency_lock_sha256": lock_hash, "normalizer_sha256": code_hash,
               "generation_spec_sha256": store.canonical_hash(resolved), "generator_output_sha256": store.canonical_hash(raw),
               "intervention": {"target": "source B", "preserves": ["missing brand", "display formatting", "adjacent character typo"],
                                "invalidates": "Reassign source B feature records within each partition; remove all identity annotations."},
               "draw_order_policy": "Independent named seed streams for entities, IDs, partitions, source order and each intervention.",
               "difficulty": raw["difficulty"]}
    serving["metadata"].update(origin="synthetic_constructed", synthetic=True, label_origin=lineage["label_origin"],
                                generation=lineage, version=fingerprint, label_coverage=coverage,
                                split_audit=split_audit, limitations=LIMITATIONS,
                                candidate_scope="Same latent partition and other source only.")
    for source in serving["metadata"]["sources"]:
        source["origin"] = "constructed by pinned Mimesis template"
    evaluation["metadata"].update(labels_complete=valid_labels, label_origin=lineage["label_origin"], generation=lineage,
                                  label_policy="Complete identity oracle within partition." if valid_labels else "Invalidated by feature reassignment; exploration only.",
                                  label_coverage=coverage, split_audit=split_audit,
                                  heldout_policy="Use fixed left-source cases from the requested latent partition, retaining unmatched queries unscored.")
    evaluation["available"] = valid_labels
    test_ids = raw["base_case_ids"]["test"]
    serving["examples"] = [{"id": "case-" + rid, "title": "Constructed evaluation record " + str(index + 1),
                             "record_id": rid, "table_id": serving["tables"][0]["id"]} for index, rid in enumerate(test_ids[:5])]
    preview.update(fingerprint=fingerprint, spec=resolved, lineage=lineage, label_coverage=coverage,
                   split_audit=split_audit, limitations=LIMITATIONS,
                   costs={"generation_and_validation_ms": round((time.monotonic() - started) * 1000, 3)},
                   diagnostics=[] if valid_labels else [{"severity": "warning", "code": "labels_invalidated", "message": "Feature reassignment invalidates identity annotations; quality scoring is unavailable."}])
    preview["counts"].update(entities=spec.entity_count, unmatched_queries=coverage["unmatched_left_queries"],
                             labeled_pairs=len(pairs) if valid_labels else 0)
    return {"spec": spec, "preview": preview, "serving": serving, "evaluation": evaluation,
            "import_spec": imported.model_dump(mode="json"), "oracle": raw["oracle"]}


def preview_generation(value: GenerationSpec | dict):
    if not _CALL_LOCK.acquire(blocking=False):
        raise RuntimeError("The local generator is busy; retry after the current operation completes.")
    try:
        epoch = _check_running()
        result = _build(value)["preview"]
        _check_running(epoch)
        return result
    finally:
        _CALL_LOCK.release()


def _descriptors(built):
    spec, preview = built["spec"], built["preview"]
    identifier, fingerprint = preview["dataset_id"], preview["fingerprint"]
    package = DatasetPackage(id=identifier, version=fingerprint, title=spec.title, task_ids=["record-retrieval"],
                origin="synthetic_constructed", preparation_handler="imported",
                specification={"schema_version": 2, "scenario_id": identifier,
                               "dataset": {"dataset": spec.title, "origin": "synthetic_constructed", "version": fingerprint,
                                           "generation": preview["lineage"]},
                               "preparation": {"source_ids": [], "format": "constructed_records_v1", "fingerprint": fingerprint}})
    scenario = ScenarioTemplate(id=identifier, dataset_id=identifier, task_id="record-retrieval", title=spec.title,
                subtitle="Constructed identity example", question="How do controlled source changes affect identity retrieval?",
                description="Evaluate a declared synthetic setting with explicit identity truth and isolated latent partitions.",
                primer_url="/docs/primers/lab.html#identity", tags=["synthetic_constructed"],
                default_request={"candidate_scope": "cross_source", "evaluation_mode": "annotated" if spec.label_policy == "preserves" else "exploration",
                                 "record_id": built["serving"]["examples"][0]["record_id"]},
                guide=[{"title": "Inspect assumptions", "body": "Review the constructed origin, latent split and intervention. Results apply to this generated setting."},
                       {"title": "Keep unmatched cases visible", "body": "Unmatched queries are unscored for recall and reciprocal rank; rankings do not establish a no-match decision."}])
    return package.model_dump(mode="json"), scenario.model_dump(mode="json")


def publish_generation(value: GenerationSpec | dict, expected_fingerprint: str):
    if not _CALL_LOCK.acquire(blocking=False):
        raise RuntimeError("The local generator is busy; retry after the current operation completes.")
    try:
        epoch = _check_running()
        built = _build(value)
        preview = built["preview"]
        if preview["fingerprint"] != expected_fingerprint:
            raise ValueError("Generation differs from its preview; preview the current controls and code again.")
        dataset, scenario = _descriptors(built)
        identifier = preview["dataset_id"]
        identity = store.preparation_identity_for(dataset, [])
        artifact_names = ("serving", "evaluation", "import_spec", "generation_spec", "oracle")
        with record_import._IMPORT_LOCK:
            base = (store.DATA_ROOT / "prepared").resolve()
            folder = base / identifier
            if folder.is_symlink():
                raise ValueError("A generated package cannot be a symbolic link.")
            registered = identifier in set(registry.dataset_ids()) | set(registry.scenario_ids())
            if registered:
                existing = registry.get_scenario(identifier)
                same_scenario = all(existing.get(key) == value for key, value in scenario.items() if key != "default_request")
                same_defaults = all(existing["default_request"].get(key) == value for key, value in scenario["default_request"].items())
                if registry.get_dataset(identifier) != dataset or not same_scenario or not same_defaults:
                    raise ValueError("The generated identifier is registered with different content.")
            if folder.exists():
                manifest = json.loads((folder / "manifest.json").read_text())
                if (manifest.get("generation_fingerprint") != expected_fingerprint or manifest.get("preparation_identity") != identity
                        or set(manifest.get("artifacts", {})) != set(artifact_names)
                        or manifest.get("benchmark", {}).get("source_hash") != store.benchmark_provenance()["source_hash"]):
                    raise ValueError("Existing generated package identity differs; immutable data will not be overwritten.")
                for reference in manifest["artifacts"].values():
                    path = (folder / reference["path"]).resolve()
                    if not path.is_relative_to(folder.resolve()) or not path.is_file() or store.sha256(path) != reference["sha256"]:
                        raise ValueError("Existing generated package is incomplete or changed.")
            elif registered:
                raise ValueError("Registered generated package files are missing.")
            else:
                base.mkdir(parents=True, exist_ok=True)
                pending = Path(tempfile.mkdtemp(prefix=".generation-", dir=base))
                try:
                    benchmark = store.benchmark_provenance()
                    serving = built["serving"]
                    serving["metadata"]["preparation"] = dict(identity, benchmark_source_hash=benchmark["source_hash"])
                    serving["metadata"]["content_hash"] = store.canonical_hash(serving["tables"])
                    serving["metadata"]["data_hash"] = serving["metadata"]["content_hash"]
                    payloads = {name: built[name] for name in artifact_names if name != "generation_spec"}
                    payloads["generation_spec"] = built["spec"].model_dump(mode="json")
                    for name, payload in payloads.items():
                        store.write_json(pending / (name + ".json"), payload)
                    artifacts = {name: {"path": name + ".json", "sha256": store.sha256(pending / (name + ".json"))} for name in artifact_names}
                    store.write_json(pending / "manifest.json", {"schema_version": 2, "scenario_id": identifier,
                        "status": "data_ready", "runnable": True, "prepared_at": datetime.now(timezone.utc).isoformat(),
                        "benchmark": benchmark, "preparation_identity": identity, "dataset": serving["metadata"], "artifacts": artifacts,
                        "generation_fingerprint": expected_fingerprint, "measured_recipes": [], "evidence_bundle": None,
                        "note": "Validated constructed example; synthetic task evidence remains separate from real-data calibration."})
                    with _STATE_LOCK:
                        _check_running(epoch)
                        pending.rename(folder)
                finally:
                    if pending.exists():
                        shutil.rmtree(pending)
            with _STATE_LOCK:
                _check_running(epoch)
                if not registered:
                    registry.register_package(dataset, scenario)
        return {"dataset_id": identifier, "scenario_id": identifier, "already_exists": registered,
                "summary": {key: preview[key] for key in ("counts", "label_coverage", "split_audit", "diagnostics", "lineage")}}
    finally:
        _CALL_LOCK.release()
