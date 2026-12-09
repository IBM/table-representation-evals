"""Serving-data boundary. Evaluation information is loaded separately."""

from __future__ import annotations

import copy
import importlib
from studio_data.store import DataUnavailable, scenario_sources, scenario_specification
from studio_data.registry import ScenarioMapping, get_scenario, get_dataset


SCENARIOS = ScenarioMapping()


def load_scenario(scenario_id: str) -> dict:
    if scenario_id not in SCENARIOS:
        raise KeyError(scenario_id)
    try:
        module = importlib.import_module("studio_data")
        payload = module.load_scenario(scenario_id)
    except Exception as exc:
        raise DataUnavailable(f"Scenario data is not ready: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataUnavailable("Scenario loader did not return a data object.")
    if payload.get("data_status", payload.get("status", "ready")) in {"planned", "preparing", "unavailable"}:
        raise DataUnavailable(payload.get("reason", "Scenario data preparation has not completed."))
    if not payload.get("tables"):
        raise DataUnavailable("No acquired serving tables are available.")
    for table in payload["tables"]:
        if not all(key in table for key in ("id", "columns", "rows")):
            raise DataUnavailable("Serving tables require IDs, columns, and rows.")
        col_ids = [c["id"] if isinstance(c, dict) else c for c in table["columns"]]
        if len(col_ids) != len(set(col_ids)):
            raise DataUnavailable("Duplicate column IDs in serving table.")
        row_ids = [str(r["id"]) for r in table["rows"]]
        if len(row_ids) != len(set(row_ids)):
            raise DataUnavailable("Duplicate row IDs in serving table.")
    return payload


def load_evaluation(scenario_id: str) -> dict:
    """Separate evaluation lookup; never supplied to candidate construction."""
    try:
        module = importlib.import_module("studio_data")
        loader = getattr(module, "load_evaluation", None)
        if loader:
            return loader(scenario_id) or {}
    except Exception as exc:
        # Serving remains usable when annotations are intentionally withheld.
        # The reason is disclosed rather than silently inventing ground truth.
        return {"available": False, "reason": str(exc)}
    return {}


def column_id(column) -> str:
    return str(column["id"] if isinstance(column, dict) else column)


def column_name(column) -> str:
    return str(column.get("name", column["id"]) if isinstance(column, dict) else column)


def columns(table: dict) -> list[dict]:
    return [dict(c, id=str(c["id"]), name=str(c.get("name", c["id"]))) if isinstance(c, dict)
            else {"id": str(c), "name": str(c), "type": "unknown"} for c in table["columns"]]


def get_table(payload: dict, table_id: str | None = None) -> dict:
    if not table_id:
        return payload["tables"][0]
    for table in payload["tables"]:
        if str(table["id"]) == table_id:
            return table
    raise ValueError(f"Unknown table ID: {table_id}")


def get_record(payload: dict, record_id: str, table_id: str | None = None) -> tuple[dict, dict]:
    candidates = [get_table(payload, table_id)] if table_id else payload["tables"]
    found = [(t, r) for t in candidates for r in t["rows"] if str(r["id"]) == record_id]
    if len(found) != 1:
        raise ValueError("Record ID is absent or ambiguous; specify a valid table and record.")
    return found[0]


def source_manifest(scenario_id: str) -> dict:
    """Authored scenario specification, available before any data is prepared."""
    specification = scenario_specification(scenario_id)
    specification["dataset"]["sources"] = scenario_sources(scenario_id)
    return specification


def summary(scenario_id: str, payload: dict | None = None, error: str | None = None) -> dict:
    result = copy.deepcopy(SCENARIOS[scenario_id])
    result.pop("guide", None)
    result["origin"] = get_dataset(scenario_id)["origin"]
    if payload is None:
        result.update(data_status="unavailable", dataset=source_manifest(scenario_id).get("dataset", {}),
                      counts={"tables": 0, "records": 0}, reason=error or "Data is not prepared.")
    else:
        metadata = payload.get("metadata", {})
        result.update(data_status="ready", dataset=metadata.get("dataset", metadata.get("name", metadata)),
                      counts={"tables": len(payload["tables"]), "records": sum(len(t["rows"]) for t in payload["tables"])})
        if result["origin"] == "synthetic_constructed":
            result.update(label_origin=metadata.get("label_origin"), generation=metadata.get("generation"))
    return result


def detail(scenario_id: str, payload: dict, preview_limit: int = 80) -> dict:
    result = summary(scenario_id, payload)
    result["metadata"] = payload.get("metadata", {})
    result["tables"] = [dict(t, columns=columns(t), rows=t["rows"][:preview_limit], row_count=len(t["rows"]), preview_limit=preview_limit) for t in payload["tables"]]
    result["examples"] = payload.get("examples", [])
    result["guide"] = SCENARIOS[scenario_id]["guide"]
    selected = payload.get("records")
    if selected:
        result["records"] = selected[:200]
    else:
        result["records"] = [dict(r, id=str(r["id"]), label=str(r.get("label", next(iter(r.get("values", {}).values()), r["id"]))), table_id=t["id"])
                             for t in payload["tables"] for r in t["rows"][:30]][:100]
    descriptor = get_scenario(scenario_id)
    result["default_request"] = {**descriptor["default_request"], **payload.get("default_request", {}),
                                 "scenario_id": scenario_id}
    if result["examples"]:
        ex = result["examples"][0]
        result["default_request"].update({k: ex[k] for k in ("query", "record_id", "table_id", "witness") if ex.get(k) is not None})
        result["default_request"]["example_id"] = ex.get("id")
    elif result["records"] and descriptor["task_family"] != "analytics":
        result["default_request"]["record_id"] = result["records"][0]["id"]
    return result
