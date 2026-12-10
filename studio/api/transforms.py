"""Typed relational controls and explicit, bounded transformations."""

from __future__ import annotations

from collections import Counter
import copy
import json
import random
import sqlite3

from api.data import columns


SAMPLE_LIMIT = 64


def typed(value):
    return [type(value).__name__, value]


def canonical(table: dict) -> Counter:
    ids = sorted(c["id"] for c in columns(table))
    return Counter(json.dumps([[c, typed(r["values"].get(c))] for c in ids], sort_keys=True, ensure_ascii=False, allow_nan=False)
                   for r in table["rows"])


def column_multisets(table: dict) -> dict:
    return {c["id"]: Counter(json.dumps(typed(r["values"].get(c["id"])), ensure_ascii=False, allow_nan=False) for r in table["rows"])
            for c in columns(table)}


def frozen_sample(table: dict) -> dict:
    sample = copy.deepcopy(table)
    sample["columns"] = columns(table)
    sample["rows"] = sample["rows"][:SAMPLE_LIMIT]
    sample["source_row_count"] = len(table["rows"])
    sample["sample_row_ids"] = [str(r["id"]) for r in sample["rows"]]
    sample["sample_rule"] = f"First {SAMPLE_LIMIT} source records, frozen before transformation; metadata IDs excluded from encoded values."
    return sample


def _permutation(size: int, seed: int) -> list[int]:
    result = list(range(size))
    random.Random(seed).shuffle(result)
    if size > 1 and result == list(range(size)):
        result = result[1:] + result[:1]
    return result


def apply(table: dict, kind: str, seed: int, column_id: str | None = None) -> tuple[dict, dict]:
    result = copy.deepcopy(table)
    col_ids = [c["id"] for c in columns(table)]
    info = {"type": kind, "seed": seed, "column_id": column_id, "changed_cells": 0,
            "row_mapping": list(range(len(table["rows"]))), "column_mapping": col_ids[:],
            "semantic_preservation": "preserved"}
    if kind == "rows":
        order = _permutation(len(table["rows"]), seed)
        result["rows"] = [result["rows"][i] for i in order]
        info["row_mapping"] = order
    elif kind == "columns":
        order = _permutation(len(col_ids), seed)
        result["columns"] = [result["columns"][i] for i in order]
        info["column_mapping"] = [c["id"] for c in result["columns"]]
    elif kind == "shuffle":
        if column_id and column_id not in col_ids:
            raise ValueError(f"Unknown shuffle column: {column_id}")
        candidates = [column_id] if column_id else col_ids[1:] + col_ids[:1]
        for selected in candidates:
            values = [r["values"].get(selected) for r in table["rows"]]
            for attempt in range(16):
                order = _permutation(len(values), seed + attempt)
                for i, row in enumerate(result["rows"]):
                    row["values"][selected] = values[order[i]]
                if canonical(result) != canonical(table):
                    info.update(column_id=selected, value_mapping=order, realized_seed=seed + attempt,
                                changed_cells=sum(typed(values[i]) != typed(values[order[i]]) for i in range(len(values))),
                                semantic_preservation="changed")
                    return result, info
            result = copy.deepcopy(table)
        raise ValueError("This column/sample cannot produce a verified relationship-changing shuffle. Choose a varying column or another table.")
    elif kind != "none":
        raise ValueError("Unsupported transformation.")
    return result, info


def variants(table: dict, seed: int, column_id: str | None = None) -> dict:
    anchor = frozen_sample(table)
    positive, positive_info = apply(anchor, "rows", seed)
    positive, positive_columns = apply(positive, "columns", seed + 1)
    positive_info["column_mapping"] = positive_columns["column_mapping"]
    negative, negative_info = apply(anchor, "shuffle", seed, column_id)
    assert canonical(anchor) == canonical(positive)
    assert canonical(anchor) != canonical(negative)
    assert column_multisets(anchor) == column_multisets(negative)
    return {"anchor": anchor, "positive": positive, "negative": negative,
            "positive_transformation": positive_info, "negative_transformation": negative_info}


def default_witness(table: dict) -> dict | None:
    if not table["rows"]:
        return None
    ids = [c["id"] for c in columns(table)]
    row = table["rows"][0]
    return {"filters": [{"column_id": c, "value": row["values"].get(c)} for c in ids[:2]],
            "selection_rule": "Equality filters on the first record's first two named columns; chosen without model scores."}


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def count_query(table: dict, witness: dict) -> tuple[int, str, list]:
    """Only a fixed parameterized SELECT COUNT template is accepted."""
    cols = columns(table)
    ids = [c["id"] for c in cols]
    filters = witness.get("filters", [])
    if not filters or any(f["column_id"] not in ids for f in filters):
        raise ValueError("Witness filters must refer to actual named columns.")
    clauses, parameters = [], []
    for item in filters:
        name = _identifier(item["column_id"])
        if item.get("value") is None:
            clauses.append(f"{name} IS NULL")
        else:
            clauses.append(f"{name} = ?")
            parameters.append(item["value"])
    query = 'SELECT COUNT(*) FROM "records" WHERE ' + " AND ".join(clauses)
    with sqlite3.connect(":memory:") as db:
        # Unaffiliated SQLite columns preserve the inserted scalar types; input
        # names are quoted, and all filter values are bound as parameters.
        db.execute('CREATE TABLE "records" (' + ", ".join(_identifier(c) for c in ids) + ")")
        db.executemany('INSERT INTO "records" VALUES (' + ",".join("?" for _ in ids) + ")",
                       [tuple(r["values"].get(c) for c in ids) for r in table["rows"]])
        db.execute("PRAGMA query_only=ON")
        count = db.execute(query, parameters).fetchone()[0]
    return count, query, parameters


def witness_comparison(before: dict, after: dict, witness: dict | None) -> dict | None:
    witness = witness or default_witness(before)
    if not witness:
        return None
    a, query, params = count_query(before, witness)
    b, _, _ = count_query(after, witness)
    return {"before_count": a, "after_count": b, "filters": witness["filters"], "query": query,
            "parameters": params, "scope": "The frozen displayed sample, not the unsampled source table.",
            "selection_rule": witness.get("selection_rule", "User/example supplied declared filters."),
            "limitation": "Equal answers to this query do not prove equal relations."}
