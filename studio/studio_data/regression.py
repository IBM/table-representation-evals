"""Validated regression data, explicit splits, and dataset-scoped identities."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import hashlib
from importlib.metadata import version
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from typing import Literal

from . import registry, store
from .contracts import Contract, DatasetPackage, IDENTIFIER_PATTERN, ScenarioTemplate
from .record_import import CSVSource, Diagnostics, _csv, _IMPORT_LOCK
from .paths import child_path
from .errors import InputValidationError

DEFAULT_DATASET = "prediction-readiness"


def feature_records(frame: pd.DataFrame) -> list[dict]:
    """Preserve parsed feature scalars and map missing values to JSON null.

    DataFrame.to_json rounds floating-point values by default. Serving rows and
    text-encoder inputs must retain the same values as the prepared feature frame.
    """
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def serialize_features(frame: pd.DataFrame) -> list[str]:
    """Use the shared row serializer with batch-independent scalar types."""
    from integration.tembed.serialization import upstream_utils
    convert = upstream_utils().convert_row_to_string
    return [convert(pd.Series(row, index=frame.columns, dtype=object)) for row in feature_records(frame)]


def fitting_identity():
    return {"implementation": {name: store.sha256(Path(__file__).parent/name) for name in ("prediction.py", "train_prediction.py", "regression.py")},
            "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")}}



def artifact_folder(dataset_id=DEFAULT_DATASET):
    identifier = registry.dataset_id(dataset_id)
    if "regression" not in registry.get_dataset(identifier)["task_ids"]:
        raise InputValidationError("Choose a registered numeric regression dataset.")
    return store.prepared_folder(identifier)


def context(dataset_id=DEFAULT_DATASET):
    identifier = registry.dataset_id(dataset_id)
    folder = artifact_folder(identifier)
    payload = store.load_scenario(identifier)
    metadata = payload["metadata"]
    target = metadata["target_column"]
    schema = [{"id": col["id"], "type": col["type"]} for col in payload["tables"][0]["columns"]]
    if target in [col["id"] for col in schema]:
        raise store.DataUnavailable("Regression target appears in the feature schema.")
    paths = {name: store.verified_artifact(identifier, name) for name in ("features", "targets", "split", "row_ids")}
    split = json.loads(paths["split"].read_text())
    row_ids = json.loads(paths["row_ids"].read_text())["values"]
    descriptor = registry.get_dataset(identifier)
    prepared = store.prepared_manifest(identifier)
    identity = {"dataset_id": identifier, "dataset_version": descriptor["version"],
                "target": target, "target_name": metadata.get("target_name", target), "unit": metadata["unit"],
                "feature_schema": schema, "split_identity": split["identity"],
                "preparation_identity": prepared["preparation_identity"],
                "task_identity": registry.execution_identity(identifier),
                "artifacts": {name: store.sha256(path) for name, path in paths.items()}}
    return {"id": identifier, "folder": folder, "payload": payload, "metadata": metadata,
            "paths": paths, "split": split, "row_ids": row_ids, "identity": identity,
            "supported_recipes": metadata.get("supported_recipes", ["raw-xgb", "minilm-xgb", "tabdpt"])}


def training_data(dataset_id=DEFAULT_DATASET):
    value = context(dataset_id)
    frame = pd.read_parquet(value["paths"]["features"])
    targets = json.loads(value["paths"]["targets"].read_text())
    labels = np.asarray(targets["values"], dtype=float)
    names = [col["id"] for col in value["identity"]["feature_schema"]]
    if list(frame.columns) != names or targets["target"] != value["identity"]["target"]:
        raise store.DataUnavailable("Regression feature or target schema differs from its package.")
    if len(frame) != len(labels) or len(frame) != len(value["row_ids"]) or len(set(value["row_ids"])) != len(frame):
        raise store.DataUnavailable("Regression features, targets, and row IDs are not aligned.")
    if not np.isfinite(labels).all():
        raise store.DataUnavailable("Regression targets must be finite numbers.")
    validate_split(value["split"], len(frame))
    if len(set(labels[value["split"]["train_ids"]])) < 2:
        raise InputValidationError("Training targets need at least two distinct values.")
    if frame.iloc[value["split"]["train_ids"]].isna().all().any():
        raise InputValidationError("Every feature needs an observed value in training.")
    store.verified_artifact(value["id"], "evaluation")
    return dict(value, frame=frame, labels=labels)


def validate_split(split, count):
    seen = set()
    for name in ("train_ids", "development_ids", "test_ids"):
        values = split.get(name)
        if not isinstance(values, list) or len(values) < 2 or any(type(i) is not int or i < 0 or i >= count for i in values):
            raise InputValidationError("Each split needs at least two valid source-row positions.")
        if len(set(values)) != len(values) or seen.intersection(values):
            raise InputValidationError("Regression splits must contain unique, disjoint row positions.")
        seen.update(values)


def group_split(groups, seed=42):
    unique = sorted(set(groups))
    if len(unique) < 10:
        raise InputValidationError("Group splitting requires at least ten distinct groups.")
    order = np.random.default_rng(seed).permutation(len(unique))
    n, m = int(.6 * len(unique)), int(.2 * len(unique))
    split = {"seed": seed, "method": "group_60_20_20", "group_counts": {},
             "scope": "Studio group split: approximately 60/20/20 of declared groups; not an upstream benchmark split."}
    for name, positions in zip(("train", "development", "test"), (order[:n], order[n:n+m], order[n+m:])):
        chosen = {unique[int(i)] for i in positions}
        split[name + "_ids"] = [i for i, group in enumerate(groups) if group in chosen]
        split["group_counts"][name] = len(chosen)
    return split


def payloads(identifier, title, frame, labels, row_ids, split, target, unit, *, target_name=None, metadata=None):
    validate_split(split, len(frame))
    if target in frame.columns or len(set(row_ids)) != len(frame) or len(labels) != len(frame):
        raise InputValidationError("Regression features, target, or row IDs are invalid.")
    if not np.isfinite(labels).all():
        raise InputValidationError("Targets must be finite numbers.")
    split = dict(split)
    split["identity"] = store.canonical_hash({key: value for key, value in split.items() if key != "identity"})
    mapping = {part: [row_ids[i] for i in split[part + "_ids"]] for part in ("train", "development", "test")}
    table_id = identifier + ".features"
    feature_values = feature_records(frame.iloc[split["test_ids"]])
    rows = [{"id": row_ids[i], "table_id": table_id, "values": values,
             "source": {"source_row_id": i, "split": "test"}}
            for i, values in zip(split["test_ids"], feature_values)]
    columns = [{"id": name, "name": name, "type": "number"} for name in frame.columns]
    examples = [{"id": f"case-{i}", "title": f"Held-out record {row['id']}", "record_id": row["id"], "table_id": table_id}
                for i, row in enumerate(rows[:8])]
    info = {"dataset": title, "target": target, "target_column": target, "target_name": target_name or target,
            "unit": unit, "feature_names": list(frame.columns), "split_identity": split["identity"],
            "split": {key: value for key, value in split.items() if not key.endswith("_ids")},
            "counts": {part: len(split[part + "_ids"]) for part in mapping},
            "supported_recipes": ["raw-xgb", "minilm-xgb"],
            "limitations": [split["scope"], "Targets are stored separately and excluded from model inputs.",
                            "Edited feature rows have no observed outcome."], **(metadata or {})}
    serving = {"id": identifier, "metadata": info,
               "tables": [{"id": table_id, "name": title + " held-out features", "columns": columns, "rows": rows,
                           "row_count": len(rows), "source_row_count": len(frame)}],
               "examples": examples, "records": [dict(row, label=examples[i]["title"]) for i, row in enumerate(rows[:8])]}
    evaluation = {"targets": {row_ids[i]: float(labels[i]) for i in split["test_ids"]}, "split": split,
                  "row_ids": mapping, "metadata": {"target": target, "unit": unit,
                  "prediction_suite_support": "heldout_evaluation_only", "label_policy": "Observed test outcomes only; edited rows have unknown truth."}}
    return serving, evaluation, split


def write_artifacts(folder, frame, labels, row_ids, target, unit, split):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / "features.parquet", index=False)
    store.write_json(folder / "targets.json", {"target": target, "unit": unit, "values": list(map(float, labels))})
    store.write_json(folder / "row_ids.json", {"values": row_ids})
    store.write_json(folder / "split.json", split)
    return {name: {"path": filename, "sha256": store.sha256(folder / filename)} for name, filename in
            (("features", "features.parquet"), ("targets", "targets.json"), ("row_ids", "row_ids.json"), ("split", "split.json"))}


class NumericFeature(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    name: str = Field(min_length=1, max_length=200)
    column: str = Field(min_length=1, max_length=128)


class NumericTarget(Contract):
    column: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    unit: str = Field(min_length=1, max_length=80)


class SplitSpec(Contract):
    method: Literal["provided", "random", "group"]
    column: str | None = Field(default=None, min_length=1, max_length=128)
    group_columns: list[str] = Field(default_factory=list, max_length=8)
    seed: int = Field(default=42, ge=0, le=4294967295)

    @model_validator(mode="after")
    def consistent(self):
        if (self.method == "provided") != (self.column is not None):
            raise InputValidationError("A split column is required only for provided splits.")
        if self.method == "group" and not self.group_columns:
            raise InputValidationError("Group splitting requires grouping columns.")
        if len(set(self.group_columns)) != len(self.group_columns):
            raise InputValidationError("Grouping columns must be unique.")
        return self


class RegressionImportSpec(Contract):
    title: str = Field(min_length=1, max_length=200)
    dataset_id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    source: CSVSource
    features: list[NumericFeature] = Field(min_length=1, max_length=32)
    target: NumericTarget
    split: SplitSpec


def analyze(value):
    spec = value if isinstance(value, RegressionImportSpec) else RegressionImportSpec.model_validate(value)
    diagnostics = Diagnostics()
    headers, rows = _csv(spec.source.csv_text, "source", diagnostics)
    required = [spec.source.id_column, spec.target.column, *[field.column for field in spec.features], *spec.split.group_columns]
    if spec.split.column: required.append(spec.split.column)
    if any(name not in headers for name in required):
        diagnostics.add("error", "missing_column", "A mapped source, target, ID, or split column is absent.")
    feature_columns = [field.column for field in spec.features]
    names = [field.id for field in spec.features]
    forbidden = {spec.source.id_column, spec.target.column, spec.split.column}
    if len(set(names)) != len(names) or len(set(feature_columns)) != len(feature_columns):
        diagnostics.add("error", "duplicate_feature", "Feature IDs and source columns must be unique.")
    if forbidden.intersection(feature_columns) or spec.target.column in names or spec.target.column in spec.split.group_columns:
        diagnostics.add("error", "target_or_identifier_leakage", "Target, record ID, and split columns must not enter features or target-based grouping.")
    ids, values, labels, groups = [], [], [], []
    split = {"method": "provided", "scope": "User-provided train/development/test rows; no upstream protocol equivalence claimed.",
             "train_ids": [], "development_ids": [], "test_ids": []}
    aliases = {"train": "train", "valid": "development", "development": "development", "test": "test", "evaluation": "test"}
    for index, row in enumerate(rows):
        identifier = row.get(spec.source.id_column, "")
        if not identifier or identifier.strip() != identifier or len(identifier) > 200:
            diagnostics.add("error", "invalid_record_id", "Source IDs must be nonempty, trimmed, and at most 200 characters.", row=index+2)
        ids.append(identifier)
        vector = []
        for field in spec.features:
            raw = row.get(field.column, "")
            try:
                number = float(raw) if raw.strip() else np.nan
                if raw.strip() and not np.isfinite(number): raise ValueError()
                vector.append(number)
            except ValueError:
                vector.append(np.nan)
                diagnostics.add("error", "invalid_number", "Features must contain finite numbers or empty missing values.", row=index+2, column=field.column)
        values.append(vector)
        try:
            target = float(row.get(spec.target.column, ""))
            if not np.isfinite(target): raise ValueError()
            labels.append(target)
        except ValueError:
            labels.append(np.nan)
            diagnostics.add("error", "invalid_target", "Every target must be a finite numeric value.", row=index+2)
        group = tuple(row.get(name, "") for name in spec.split.group_columns)
        groups.append(group)
        if spec.split.group_columns and any(not part.strip() for part in group):
            diagnostics.add("error", "missing_group", "Grouping values must not be missing.", row=index+2)
        if spec.split.method == "provided":
            part = aliases.get(row.get(spec.split.column))
            if part is None: diagnostics.add("error", "invalid_split", "Use train, valid/development, or test/evaluation.", row=index+2)
            else: split[part + "_ids"].append(index)
    if len(set(ids)) != len(ids): diagnostics.add("error", "duplicate_record_id", "Source IDs must be unique.")
    if len(rows) < 30: diagnostics.add("error", "too_few_rows", "Regression intake requires at least 30 source rows.")
    frame = pd.DataFrame(values, columns=names)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    try:
        if spec.split.method == "group":
            split = group_split(groups, spec.split.seed)
            split["group_columns"] = spec.split.group_columns
        elif spec.split.method == "random":
            order = np.random.default_rng(spec.split.seed).permutation(len(rows)).tolist()
            n, m = int(.6*len(rows)), int(.2*len(rows))
            split = {"method": "random_60_20_20", "seed": spec.split.seed, "train_ids": order[:n],
                     "development_ids": order[n:n+m], "test_ids": order[n+m:],
                     "scope": "Studio seeded row-random split; repeated entities or settings may cross splits."}
        validate_split(split, len(rows))
        if spec.split.group_columns:
            parts = [{groups[i] for i in split[name + "_ids"]} for name in ("train", "development", "test")]
            if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
                raise InputValidationError("Declared groups overlap across provided splits.")
        if frame.iloc[split["train_ids"]].isna().all().any():
            raise InputValidationError("Every feature needs a nonmissing training value.")
        if len(set(labels[i] for i in split["train_ids"])) < 2:
            raise InputValidationError("Training targets need at least two distinct values.")
    except InputValidationError as exc:
        diagnostics.add("error", "invalid_split", exc.public_detail)
    except ValueError:
        diagnostics.add("error", "invalid_split", "The declared split could not be validated. Review the split method and source rows.")
    task = registry.get_task("regression")
    task.pop("title", None)
    for metric in task["metrics"]: metric.pop("title", None)
    fingerprint = store.canonical_hash({"format": "regression_csv_v1", "spec": spec.model_dump(mode="json", exclude={"dataset_id"}),
                                        "task": task})
    identifier = spec.dataset_id or "regression-" + fingerprint[:16]
    preview = {"valid": not diagnostics.counts["error"], "fingerprint": fingerprint, "dataset_id": identifier,
               "counts": {"rows": len(rows), "features": len(names), **{name: len(split.get(name+"_ids", [])) for name in ("train", "development", "test")}},
               "target": spec.target.model_dump(mode="json"), "missing_features": {name: int(frame[name].isna().sum()) for name in dict.fromkeys(names)},
               "split": {key: value for key, value in split.items() if not key.endswith("_ids")},
               "diagnostics": diagnostics.output(), "diagnostic_counts": dict(diagnostics.counts)}
    return spec, preview, frame, np.array(labels), ["row:"+value for value in ids], split


def preview_regression(value):
    return analyze(value)[1]


def import_regression(value, expected_fingerprint):
    spec, preview, frame, labels, row_ids, split = analyze(value)
    if not preview["valid"]: raise InputValidationError("Regression validation failed: " + next(item["message"] for item in preview["diagnostics"] if item["severity"] == "error"))
    if preview["fingerprint"] != expected_fingerprint: raise InputValidationError("The import differs from its preview; preview again.")
    identifier = preview["dataset_id"]
    dataset = DatasetPackage(id=identifier, title=spec.title, version=preview["fingerprint"], task_ids=["regression"], origin="real_imported", preparation_handler="imported",
                             specification={"schema_version": 2, "scenario_id": identifier, "dataset": {"dataset": spec.title, "target": spec.target.column, "unit": spec.target.unit},
                                            "preparation": {"source_ids": [], "format": "regression_csv_v1", "fingerprint": preview["fingerprint"]}}).model_dump(mode="json")
    scenario = ScenarioTemplate(id=identifier, dataset_id=identifier, task_id="regression", title=spec.title,
                                question=f"How accurately can these features predict {spec.target.name}?", primer_url="/docs/primers/lab.html#prediction").model_dump(mode="json")
    identity = store.preparation_identity_for(dataset, [])
    with _IMPORT_LOCK:
        base = child_path(store.DATA_ROOT, "prepared")
        folder = child_path(base, identifier)
        registered = identifier in set(registry.dataset_ids()) | set(registry.scenario_ids())
        if registered and (registry.get_dataset(identifier) != dataset or registry.get_scenario(identifier)["dataset_id"] != identifier):
            raise InputValidationError("Dataset ID already exists with different content.")
        if folder.exists():
            manifest = json.loads(child_path(folder, "manifest.json").read_text())
            expected = {"serving", "evaluation", "import_spec", "features", "targets", "row_ids", "split"}
            if manifest.get("import_fingerprint") != preview["fingerprint"] or manifest.get("preparation_identity") != identity or not expected.issubset(manifest.get("artifacts", {})) or set(manifest.get("artifacts", {})) - expected - {"models"}:
                raise InputValidationError("Existing immutable package differs or is incomplete.")
            if manifest.get("benchmark", {}).get("source_hash") != store.benchmark_provenance()["source_hash"]:
                raise InputValidationError("Existing package benchmark source differs.")
            for reference in manifest["artifacts"].values():
                path = child_path(folder, reference["path"])
                if not path.is_file() or store.sha256(path) != reference["sha256"]:
                    raise InputValidationError("Existing immutable package contents changed.")
        elif registered: raise InputValidationError("Registered package data is missing.")
        else:
            base.mkdir(parents=True, exist_ok=True)
            pending = Path(tempfile.mkdtemp(prefix=".regression-", dir=base))
            try:
                serving, evaluation, split = payloads(identifier, spec.title, frame, labels, row_ids, split, spec.target.column, spec.target.unit,
                    target_name=spec.target.name, metadata={"origin": "real_imported", "synthetic": False,
                    "sources": [{"filename": spec.source.filename, "sha256": hashlib.sha256(spec.source.csv_text.encode("utf-8")).hexdigest()}]})
                for column, feature in zip(serving["tables"][0]["columns"], spec.features):
                    column["name"] = feature.name
                artifacts = write_artifacts(pending, frame, labels, row_ids, spec.target.column, spec.target.unit, split)
                benchmark = store.benchmark_provenance()
                serving["metadata"].update(preparation=dict(identity, benchmark_source_hash=benchmark["source_hash"]),
                                            content_hash=store.canonical_hash(serving["tables"]), data_hash=store.canonical_hash(serving["tables"]), status="ready")
                for name, payload in (("serving", serving), ("evaluation", evaluation), ("import_spec", spec.model_dump(mode="json"))):
                    store.write_json(pending / (name+".json"), payload)
                    artifacts[name] = {"path": name+".json", "sha256": store.sha256(pending/(name+".json"))}
                store.write_json(pending/"manifest.json", {"schema_version": 2, "scenario_id": identifier, "status": "data_ready", "runnable": True,
                    "prepared_at": datetime.now(timezone.utc).isoformat(), "benchmark": benchmark, "preparation_identity": identity,
                    "dataset": serving["metadata"], "artifacts": artifacts, "import_fingerprint": preview["fingerprint"], "measured_recipes": []})
                pending.rename(folder)
            finally:
                if pending.exists(): shutil.rmtree(pending)
        if not registered: registry.register_package(dataset, scenario)
    return {"dataset_id": identifier, "scenario_id": identifier, "already_exists": registered, "summary": preview,
            "next_step": f"Fit pipelines with python scripts/train_prediction.py --dataset {identifier} --recipes raw-xgb minilm-xgb"}
