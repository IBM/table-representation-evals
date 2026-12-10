"""Bounded CSV intake for the existing record-retrieval task."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Literal

from pydantic import Field

from . import registry, store
from .contracts import Contract, DatasetPackage, IDENTIFIER_PATTERN, ScenarioTemplate
from .paths import child_path
from .errors import InputValidationError


MAX_SOURCE_BYTES = 5_000_000
MAX_LABEL_BYTES = 3_000_000
MAX_SOURCE_ROWS = 10_000
MAX_PAIRS = 100_000
MAX_COLUMNS = 128
MAX_CELL = 4096
_IMPORT_LOCK = threading.RLock()
_SPLITS = {"train": "train", "valid": "valid", "development": "valid", "test": "test", "evaluation": "test"}


class CSVSource(Contract):
    name: str = Field(min_length=1, max_length=200)
    filename: str = Field(default="records.csv", max_length=256)
    csv_text: str = Field(min_length=1, max_length=MAX_SOURCE_BYTES)
    id_column: str = Field(min_length=1, max_length=128)


class RecordField(Contract):
    id: str = Field(pattern=IDENTIFIER_PATTERN)
    name: str = Field(min_length=1, max_length=200)
    left_column: str | None = Field(default=None, min_length=1, max_length=128)
    right_column: str | None = Field(default=None, min_length=1, max_length=128)


class PairLabels(Contract):
    filename: str = Field(default="labels.csv", max_length=256)
    csv_text: str = Field(min_length=1, max_length=MAX_LABEL_BYTES)
    left_id_column: str = Field(default="left_id", min_length=1, max_length=128)
    right_id_column: str = Field(default="right_id", min_length=1, max_length=128)
    label_column: str = Field(default="label", min_length=1, max_length=128)
    split_column: str | None = Field(default=None, min_length=1, max_length=128)
    default_split: Literal["train", "valid", "test"] = "test"


class RecordImportSpec(Contract):
    title: str = Field(min_length=1, max_length=200)
    dataset_id: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    left: CSVSource
    right: CSVSource
    fields: list[RecordField] = Field(min_length=1, max_length=32)
    labels: PairLabels | None = None
    require_entity_disjoint: bool = False


class Diagnostics:
    def __init__(self):
        self.items = []
        self.counts = Counter()

    def add(self, severity, code, message, **location):
        self.counts[severity] += 1
        if len(self.items) < 40:
            self.items.append({"severity": severity, "code": code, "message": message, **location})

    def output(self):
        items = self.items[:]
        if sum(self.counts.values()) > len(items):
            items.append({"severity": "error" if self.counts["error"] else "warning",
                          "code": "diagnostics_truncated", "message": "Additional diagnostics were omitted; correct the listed issues and preview again.",
                          "count": sum(self.counts.values()) - len(items)})
        return items


def _csv(text, source, diagnostics, *, max_bytes=MAX_SOURCE_BYTES, max_rows=MAX_SOURCE_ROWS):
    try:
        byte_count = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        diagnostics.add("error", "invalid_encoding", "Use a valid UTF-8 CSV.", source=source)
        return [], []
    if byte_count > max_bytes:
        diagnostics.add("error", "file_too_large", f"{source} exceeds the {max_bytes:,}-byte limit.", source=source)
        return [], []
    if "\x00" in text or "\ufffd" in text:
        diagnostics.add("error", "invalid_encoding", "Use a UTF-8 CSV without NUL or replacement characters.", source=source)
        return [], []
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    try:
        headers = next(reader, [])
        if (not headers or len(headers) > MAX_COLUMNS or len(set(headers)) != len(headers)
                or any(not value.strip() or len(value) > 128 for value in headers)):
            diagnostics.add("error", "invalid_headers", "CSV headers must be nonempty, unique, and bounded to 128 columns and characters per name.", source=source)
            return [], []
        rows = []
        for position, values in enumerate(reader, 2):
            if position - 1 > max_rows:
                diagnostics.add("error", "too_many_rows", f"{source} exceeds the {max_rows:,}-row limit.", source=source)
                break
            if len(values) != len(headers):
                diagnostics.add("error", "column_count", "The row does not have the same number of fields as the header.", source=source, row=position)
                continue
            if any(len(value) > MAX_CELL for value in values):
                diagnostics.add("error", "cell_too_long", f"Cell values must not exceed {MAX_CELL:,} characters.", source=source, row=position)
                continue
            rows.append(dict(zip(headers, values)))
        if not rows:
            diagnostics.add("error", "empty_csv", "The CSV needs at least one data row.", source=source)
        return headers, rows
    except csv.Error:
        diagnostics.add("error", "malformed_csv", "CSV parsing failed. Check quoting and field boundaries near the reported row.", source=source, row=reader.line_num)
        return [], []


def inspect_csv(csv_text: str, filename: str = "records.csv") -> dict:
    """Inspect headers with the same parser used by preview and publication."""
    diagnostics = Diagnostics()
    try:
        filename.encode("utf-8")
    except UnicodeEncodeError:
        diagnostics.add("error", "invalid_encoding", "The filename must contain valid Unicode characters.")
        filename = "CSV"
    headers, rows = _csv(csv_text, filename[:256], diagnostics, max_rows=MAX_PAIRS)
    return {"valid": not diagnostics.counts["error"], "headers": headers, "rows": rows[:5],
            "row_count": len(rows), "diagnostics": diagnostics.output()}


def _component_audit(pairs):
    parents = {}

    def find(node):
        parents.setdefault(node, node)
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for pair in pairs:
        left, right = find(pair["left_id"]), find(pair["right_id"])
        if pair["label"] == 1 and left != right:
            parents[max(left, right)] = min(left, right)
    groups = {node: find(node) for node in parents}
    referenced, positive = {}, {}
    for split in ("train", "valid", "test"):
        rows = [pair for pair in pairs if pair["split"] == split]
        referenced[split] = {groups[pair[key]] for pair in rows for key in ("left_id", "right_id")}
        positive[split] = {groups[pair[key]] for pair in rows if pair["label"] == 1 for key in ("left_id", "right_id")}
    overlaps = {f"{left}:{right}": len(referenced[left] & referenced[right])
                for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    conflicts = sum(pair["label"] == 0 and groups[pair["left_id"]] == groups[pair["right_id"]] for pair in pairs)
    return {"policy": "provided_pair_splits", "known_component_overlap": overlaps,
            "positive_component_overlap": {key: len(positive[key.split(":")[0]] & positive[key.split(":")[1]]) for key in overlaps},
            "entity_disjoint": not any(overlaps.values()) if pairs else None,
            "negative_within_positive_component": conflicts,
            "scope": "Components use known positive judgments only. Candidate records remain in the declared serving corpus."}


def _analyze(value):
    spec = value if isinstance(value, RecordImportSpec) else RecordImportSpec.model_validate(value)
    diagnostics = Diagnostics()
    ids, rendered = {}, {}
    canonical = [field.id for field in spec.fields]
    if len(set(canonical)) != len(canonical):
        diagnostics.add("error", "duplicate_field", "Mapped feature IDs must be unique.")
    for field in spec.fields:
        if field.left_column is None and field.right_column is None:
            diagnostics.add("error", "unmapped_field", "Each feature needs a source column on at least one side.", column=field.id)
    for side, source, mapping in (("A", spec.left, "left_column"), ("B", spec.right, "right_column")):
        headers, rows = _csv(source.csv_text, side, diagnostics)
        ids[side], rendered[side] = set(), []
        if source.id_column not in headers:
            diagnostics.add("error", "missing_id_column", "Choose an ID column that exists in this CSV.", source=side, column=source.id_column)
        selected = [getattr(field, mapping) for field in spec.fields if getattr(field, mapping) is not None]
        if not selected:
            diagnostics.add("error", "no_mapped_features", "Map at least one feature column from each source.", source=side)
        if len(set(selected)) != len(selected):
            diagnostics.add("error", "repeated_source_column", "A source column can map to only one feature.", source=side)
        for column in selected:
            if column not in headers:
                diagnostics.add("error", "missing_feature_column", "A mapped feature column is absent from the CSV.", source=side, column=column)
            if column == source.id_column:
                diagnostics.add("error", "identifier_feature", "Record IDs join labels and must not be representation features.", source=side, column=column)
        for position, row in enumerate(rows, 2):
            original_id = row.get(source.id_column, "")
            if not original_id or original_id != original_id.strip() or len(original_id) > 200:
                diagnostics.add("error", "invalid_record_id", "IDs must be nonempty, at most 200 characters, and have no surrounding whitespace.", source=side, row=position)
                continue
            if original_id in ids[side]:
                diagnostics.add("error", "duplicate_record_id", "Record IDs must be unique within each source.", source=side, row=position)
                continue
            ids[side].add(original_id)
            values = {field.id: row.get(getattr(field, mapping)) or None for field in spec.fields}
            values = {key: None if isinstance(item, str) and not item.strip() else item for key, item in values.items()}
            if not any(item is not None for item in values.values()):
                diagnostics.add("error", "empty_record_features", "The record has no nonempty mapped feature.", source=side, row=position)
            rendered[side].append({"id": f"{side}_{original_id}", "values": values,
                                   "source": {"side": side, "name": source.name, "original_id": original_id}})
        duplicates = len(rendered[side]) - len({tuple(row["values"].get(key) for key in canonical) for row in rendered[side]})
        if duplicates:
            diagnostics.add("warning", "duplicate_feature_rows", "Some distinct IDs have identical mapped features; records are retained.", source=side, count=duplicates)
    pairs = []
    if spec.labels is not None:
        labels = spec.labels
        headers, rows = _csv(labels.csv_text, "labels", diagnostics, max_bytes=MAX_LABEL_BYTES, max_rows=MAX_PAIRS)
        required = [labels.left_id_column, labels.right_id_column, labels.label_column] + ([labels.split_column] if labels.split_column else [])
        if len(set(required)) != len(required):
            diagnostics.add("error", "repeated_label_column", "Label ID, value, and split mappings must refer to distinct columns.", source="labels")
        for column in required:
            if column not in headers:
                diagnostics.add("error", "missing_label_column", "A required label column is absent from the CSV.", source="labels", column=column)
        seen = {}
        for position, row in enumerate(rows, 2):
            left, right = row.get(labels.left_id_column), row.get(labels.right_id_column)
            label = row.get(labels.label_column)
            split = row.get(labels.split_column) if labels.split_column else labels.default_split
            if left not in ids["A"] or right not in ids["B"]:
                diagnostics.add("error", "unknown_label_record", "The label references a record missing from its declared source.", source="labels", row=position)
                continue
            if label not in ("0", "1"):
                diagnostics.add("error", "invalid_label", "Known judgments must be 0 or 1; omit unknown pairs.", source="labels", row=position)
                continue
            if split not in _SPLITS:
                diagnostics.add("error", "invalid_split", "Use train, valid/development, or test/evaluation as the split.", source="labels", row=position)
                continue
            split = _SPLITS[split]
            key = (left, right)
            if key in seen:
                code = "conflicting_label" if seen[key][0] != label else "pair_split_overlap" if seen[key][1] != split else "duplicate_pair"
                diagnostics.add("error", code, "Each source pair must have exactly one judgment and split.", source="labels", row=position)
                continue
            seen[key] = (label, split)
            pairs.append({"left_id": f"A_{left}", "right_id": f"B_{right}", "label": int(label), "split": split})
    audit = _component_audit(pairs)
    if audit["negative_within_positive_component"]:
        diagnostics.add("error", "inconsistent_identity_labels", "A negative pair belongs to the same group through positive labels.", count=audit["negative_within_positive_component"])
    if audit["entity_disjoint"] is False:
        diagnostics.add("error" if spec.require_entity_disjoint else "warning", "entity_split_overlap",
                        "Known identity groups occur in labeled pairs in more than one split. The provided split is not entity-disjoint.")
    if not pairs:
        diagnostics.add("warning", "no_labels", "No pair judgments are available. This package supports exploration without quality claims.")
    elif not any(pair["label"] == 1 for pair in pairs):
        diagnostics.add("warning", "no_positive_labels", "No relevant candidates are labeled; recall and reciprocal rank cannot be measured.")
    counts = {"left_records": len(rendered["A"]), "right_records": len(rendered["B"]),
              "records": sum(len(rows) for rows in rendered.values()), "features": len(spec.fields), "labeled_pairs": len(pairs)}
    possible = counts["left_records"] * counts["right_records"]
    coverage = {"policy": "sparse_judgments", "labels_complete": False, "known_pairs": len(pairs),
                "possible_cross_source_pairs": possible, "unknown_pairs": possible - len(pairs),
                "judged_fraction": len(pairs) / possible if possible else None,
                "positive_pairs": sum(pair["label"] == 1 for pair in pairs),
                "negative_pairs": sum(pair["label"] == 0 for pair in pairs),
                "split_counts": {split: sum(pair["split"] == split for pair in pairs) for split in ("train", "valid", "test")}}
    task = registry.get_task("record-retrieval")
    task.pop("title", None)
    for metric in task["metrics"]:
        metric.pop("title", None)
    fingerprint_payload = {"import_format": "1.0", "task": task,
                           "spec": spec.model_dump(mode="json", exclude={"dataset_id"})}
    try:
        fingerprint = store.canonical_hash(fingerprint_payload)
    except UnicodeEncodeError:
        diagnostics.add("error", "invalid_encoding", "Submitted text must contain valid Unicode characters.")
        fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    identifier = spec.dataset_id or f"records-{fingerprint[:16]}"
    preview = {"valid": not diagnostics.counts["error"], "fingerprint": fingerprint, "dataset_id": identifier,
               "counts": counts, "fields": [field.model_dump(mode="json") for field in spec.fields],
               "preview": {"left": rendered["A"][:5], "right": rendered["B"][:5]},
               "label_coverage": coverage, "split_audit": audit, "diagnostics": diagnostics.output(),
               "diagnostic_counts": dict(diagnostics.counts)}
    return spec, preview, rendered, pairs


def preview_records(spec: RecordImportSpec | dict) -> dict:
    return _analyze(spec)[1]


def build_record_payloads(value: RecordImportSpec | dict) -> dict:
    """Validate and construct data without publishing it; used by pinned sources."""
    spec, preview, rendered, pairs = _analyze(value)
    if not preview["valid"]:
        message = next(item["message"] for item in preview["diagnostics"] if item["severity"] == "error")
        raise InputValidationError(f"Record data validation failed: {message}")
    serving, evaluation = _payloads(spec, preview, rendered, pairs)
    return {"serving": serving, "evaluation": evaluation, "preview": preview}


def _payloads(spec, preview, rendered, pairs):
    identifier = preview["dataset_id"]
    table_id = f"{identifier}.records"
    rows = [dict(row, table_id=table_id) for side in ("A", "B") for row in rendered[side]]
    columns = [{"id": field.id, "name": field.name, "type": "text"} for field in spec.fields]
    examples = [{"id": f"record-{index}", "title": str(next(iter(row["values"].values())) or row["id"]),
                 "record_id": row["id"], "table_id": table_id} for index, row in enumerate(rendered["A"][:5])]
    sources = [{"id": side, "name": source.name, "filename": source.filename,
                "sha256": hashlib.sha256(source.csv_text.encode("utf-8")).hexdigest(),
                "bytes": len(source.csv_text.encode("utf-8")), "origin": "user-supplied CSV"}
               for side, source in (("A", spec.left), ("B", spec.right))]
    metadata = {"dataset": spec.title, "version": preview["fingerprint"], "origin": "real_imported",
                "synthetic": False, "sources": sources, "status": "ready", "label_coverage": preview["label_coverage"],
                "split_audit": preview["split_audit"], "counts": preview["counts"],
                "candidate_scope": "Declared records excluding self; the default restricts candidates to the other source.",
                "limitations": ["Unannotated pairs are unknown, not negatives.",
                                "Imported source rights remain with their owners; these files are local runtime state.",
                                preview["split_audit"]["scope"]]}
    serving = {"id": identifier, "metadata": metadata,
               "tables": [{"id": table_id, "name": spec.title, "columns": columns, "rows": rows,
                           "row_count": len(rows), "source_row_count": len(rows)}],
               "examples": examples, "records": [dict(row, label=str(next(iter(row["values"].values())) or row["id"])) for row in rows[:200]]}
    evaluation = {"available": bool(pairs), "pairs": pairs,
                  "metadata": {"labels_complete": False, "label_policy": "Sparse supplied judgments; absent pairs remain unknown.",
                               "label_coverage": preview["label_coverage"], "split_audit": preview["split_audit"],
                               "guided_record_ids": [], "preview_record_ids": [item["record_id"] for item in examples],
                               "heldout_policy": "Use supplied validation/test positive queries without label-based example selection; candidate corpus remains declared separately."}}
    return serving, evaluation


def _descriptors(spec, preview):
    identifier = preview["dataset_id"]
    dataset = DatasetPackage(id=identifier, version=preview["fingerprint"], title=spec.title,
                             task_ids=["record-retrieval"], origin="real_imported", preparation_handler="imported",
                             specification={"schema_version": 2, "scenario_id": identifier,
                                            "dataset": {"dataset": spec.title, "version": preview["fingerprint"],
                                                        "origin": "real_imported", "label_policy": "sparse_judgments"},
                                            "preparation": {"source_ids": [], "import_format": "1.0",
                                                            "fingerprint": preview["fingerprint"]}}).model_dump(mode="json")
    scenario = ScenarioTemplate(id=identifier, dataset_id=identifier, task_id="record-retrieval", title=spec.title,
                                subtitle="Imported records", description="Compare corresponding records in your two sources.",
                                question="Which records refer to the same entity?",
                                primer_url="/docs/primers/lab.html#identity",
                                default_request={"candidate_scope": "cross_source",
                                                 "evaluation_mode": "annotated" if preview["counts"]["labeled_pairs"] else "exploration"},
                                guide=[{"title": "Inspect", "body": "Review mapped fields and source identity before comparing."},
                                       {"title": "Evaluate", "body": "Only supplied pair judgments support quality measurements; missing judgments remain unknown."}]).model_dump(mode="json")
    return dataset, scenario


def _check_existing(folder, fingerprint, identity):
    try:
        manifest = json.loads(child_path(folder, "manifest.json").read_text())
        if manifest.get("import_fingerprint") != fingerprint or manifest.get("preparation_identity") != identity:
            raise InputValidationError("An existing package has different content or preparation identity; choose a new dataset ID.")
        if manifest.get("benchmark", {}).get("source_hash") != store.benchmark_provenance()["source_hash"]:
            raise InputValidationError("The existing package uses a different benchmark source; choose a new dataset ID.")
        if set(manifest["artifacts"]) != {"serving", "evaluation", "import_spec"}:
            raise InputValidationError("The existing package is incomplete; its immutable contents will not be overwritten.")
        for reference in manifest["artifacts"].values():
            path = child_path(folder, reference["path"])
            if not path.is_file() or store.sha256(path) != reference["sha256"]:
                raise InputValidationError("The existing package is incomplete or changed; its immutable contents will not be overwritten.")
        return manifest
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise InputValidationError("The existing package is incomplete; its contents will not be overwritten.") from exc


def import_records(value: RecordImportSpec | dict, expected_fingerprint: str) -> dict:
    """Publish only the exact validated preview; retry safely after partial publication."""
    spec, preview, rendered, pairs = _analyze(value)
    if not preview["valid"]:
        message = next(item["message"] for item in preview["diagnostics"] if item["severity"] == "error")
        raise InputValidationError(f"Import validation failed: {message}")
    if expected_fingerprint != preview["fingerprint"]:
        raise InputValidationError("The import differs from its preview. Preview the current files and mappings again.")
    dataset, scenario = _descriptors(spec, preview)
    identity = store.preparation_identity_for(dataset, [])
    identifier = preview["dataset_id"]
    with _IMPORT_LOCK:
        existing_ids = set(registry.dataset_ids()) | set(registry.scenario_ids())
        base = child_path(store.DATA_ROOT, "prepared")
        folder = child_path(base, identifier)
        registered = identifier in existing_ids
        if registered:
            existing = registry.get_dataset(identifier)
            if existing != dataset or registry.get_scenario(identifier)["dataset_id"] != identifier:
                raise InputValidationError("The dataset ID is already registered with different content; choose a new ID.")
        if folder.exists():
            _check_existing(folder, preview["fingerprint"], identity)
        elif registered:
            raise InputValidationError("Registered package files are missing; restore them or choose a new dataset ID.")
        else:
            base.mkdir(parents=True, exist_ok=True)
            pending = Path(tempfile.mkdtemp(prefix=".import-", dir=base))
            try:
                serving, evaluation = _payloads(spec, preview, rendered, pairs)
                benchmark = store.benchmark_provenance()
                serving["metadata"]["preparation"] = dict(identity, benchmark_source_hash=benchmark["source_hash"])
                serving["metadata"]["content_hash"] = store.canonical_hash(serving["tables"])
                serving["metadata"]["data_hash"] = serving["metadata"]["content_hash"]
                for name, payload in (("serving", serving), ("evaluation", evaluation),
                                      ("import_spec", spec.model_dump(mode="json"))):
                    store.write_json(pending / f"{name}.json", payload)
                artifacts = {name: {"path": f"{name}.json", "sha256": store.sha256(pending / f"{name}.json")}
                             for name in ("serving", "evaluation", "import_spec")}
                store.write_json(pending / "manifest.json", {
                    "schema_version": 2, "scenario_id": identifier, "status": "data_ready", "runnable": True,
                    "prepared_at": datetime.now(timezone.utc).isoformat(), "benchmark": benchmark,
                    "preparation_identity": identity, "dataset": serving["metadata"], "artifacts": artifacts,
                    "import_fingerprint": preview["fingerprint"], "measured_recipes": [], "evidence_bundle": None,
                    "note": "Validated imported records. Model availability and measured evidence are separate states.",
                })
                pending.rename(folder)
            finally:
                if pending.exists():
                    shutil.rmtree(pending)
        if not registered:
            registry.register_package(dataset, scenario)
    return {"dataset_id": identifier, "scenario_id": identifier, "already_exists": registered,
            "summary": {key: preview[key] for key in ("counts", "label_coverage", "split_audit", "diagnostics")}}
