"""Prepare authentic, bounded research scenarios from hash-pinned public data."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import os
import pickle
from pathlib import Path
import sqlite3
import zipfile

import numpy as np
import pandas as pd

from .acquisition import acquire
from .registry import dataset_id, get_dataset
from .store import DATA_ROOT, SCENARIO_IDS, benchmark_provenance, canonical_hash, preparation_identity, scenario_sources, scenario_specification, sha256, write_json


def benchmark_root() -> Path:
    from integration.tembed.source import resolve_source
    return Path(resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1").root)


def columns(names, types=None):
    return [{"id": n, "name": n, "type": (types or {}).get(n, "text")} for n in names]


def _record(table_id, row_id, values, **source):
    return {"id": str(row_id), "table_id": table_id, "values": values, "source": source}


def save_scenario(sid, serving, evaluation, *, extras=None):
    folder = DATA_ROOT / "prepared" / sid
    benchmark = benchmark_provenance()
    identity = preparation_identity(sid)
    serving["metadata"]["sources"] = scenario_sources(sid)
    serving["metadata"]["preparation"] = dict(identity, benchmark_source_hash=benchmark["source_hash"])
    serving["metadata"]["content_hash"] = canonical_hash({"tables": serving["tables"], "sources": serving["metadata"].get("sources"), "split": serving["metadata"].get("split")})
    serving["metadata"]["data_hash"] = serving["metadata"]["content_hash"]
    serving["metadata"]["status"] = "ready"
    serving["metadata"]["synthetic"] = False
    write_json(folder / "serving.json", serving)
    write_json(folder / "evaluation.json", evaluation)
    artifacts = {kind: {"path": f"{kind}.json", "sha256": sha256(folder / f"{kind}.json")} for kind in ("serving", "evaluation")}
    artifacts.update(extras or {})
    prior_path = folder / "manifest.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    manifest = {
        "schema_version": 2, "scenario_id": sid, "status": "data_ready", "runnable": True,
        "prepared_at": datetime.now(timezone.utc).isoformat(), "benchmark": benchmark,
        "preparation_identity": identity, "dataset": serving["metadata"],
        "artifacts": artifacts, "measured_recipes": [], "evidence_bundle": None,
        "note": "Real data is ready. Model availability and measured evaluation are separate runtime/artifact states.",
    }
    unchanged = (prior.get("schema_version") == 2 and prior.get("preparation_identity") == identity
                 and prior.get("benchmark", {}).get("source_hash") == benchmark["source_hash"]
                 and all(prior.get("artifacts", {}).get(key) == value for key, value in artifacts.items()))
    if unchanged:
        for key in ("status", "measured_recipes", "evidence_bundle"):
            if key in prior: manifest[key] = prior[key]
        if "models" in prior.get("artifacts", {}):
            manifest["artifacts"]["models"] = prior["artifacts"]["models"]
    write_json(prior_path, manifest)
    print(f"Prepared {sid}: {len(serving['tables'])} tables, {sum(len(t['rows']) for t in serving['tables'])} serving rows", flush=True)


def _sql_table(conn, database, name, *, projection=None, sql=None):
    info = list(conn.execute(f'PRAGMA table_info("{name}")'))
    names = projection or [c[1] for c in info if c[2].upper() != "BLOB"]
    types = {c[1]: c[2].lower() or "text" for c in info}
    tid = f"{database}.{name}"
    query = sql or f'SELECT rowid, {", ".join(chr(34)+c+chr(34) for c in names)} FROM "{name}" ORDER BY rowid LIMIT 32'
    rows = [_record(tid, f"{tid}:{row[0]}", dict(zip(names, row[1:])), database=database, table=name, sqlite_rowid=row[0]) for row in conn.execute(query)]
    return {"id": tid, "name": name, "database": database, "columns": columns(names, types), "rows": rows,
            "row_count": len(rows), "source_row_count": conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0],
            "selection": {"sql": query, "projection": names, "kind": "bounded_actual_source_rows"}}


def prepare_analytics(assets):
    upstream = benchmark_root()
    tables = []
    projection = ["FL_DATE", "TAIL_NUM", "ORIGIN", "DEST", "CRS_DEP_TIME", "DEP_TIME", "DEP_DELAY"]
    for database in ("airline", "book_publishing_company", "shipping"):
        with sqlite3.connect(f"file:{assets[database]}?mode=ro", uri=True) as conn:
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
                if name == "Airlines":
                    # A declared guided corpus: sampling uses actual fields, not benchmark answers.
                    subqueries = []
                    for origin, destination in (("PHL", "MDT"), ("PHL", "BOS"), ("JFK", "MDT"), ("JFK", "BOS")):
                        subqueries.append(f"SELECT rowid FROM Airlines WHERE FL_DATE='2018/8/13' AND ORIGIN='{origin}' AND DEST='{destination}' ORDER BY rowid LIMIT 8")
                    ids = sorted({row[0] for q in subqueries for row in conn.execute(q)})
                    query = f'SELECT rowid, {", ".join(projection)} FROM Airlines WHERE rowid IN ({",".join(map(str,ids))}) ORDER BY rowid'
                    table = _sql_table(conn, database, name, projection=projection, sql=query)
                elif name == "Airports":
                    table = _sql_table(conn, database, name, sql="SELECT rowid, Code, Description FROM Airports WHERE Code IN ('PHL','MDT','JFK','BOS') OR rowid <= 24 ORDER BY rowid")
                elif name == "authors":
                    table = _sql_table(conn, database, name, projection=["au_id", "au_lname", "au_fname", "city", "state", "contract"])
                elif name == "employee":
                    table = _sql_table(conn, database, name, projection=["emp_id", "fname", "lname", "job_id", "job_lvl", "pub_id", "hire_date"])
                elif name == "pub_info":
                    table = _sql_table(conn, database, name, projection=["pub_id"])
                elif name == "customer":
                    table = _sql_table(conn, database, name, projection=["cust_id", "cust_name", "annual_revenue", "cust_type", "city", "state"])
                elif name == "driver":
                    table = _sql_table(conn, database, name, projection=["driver_id", "first_name", "last_name", "city", "state"])
                else:
                    table = _sql_table(conn, database, name)
                tables.append(table)
    examples = [
        {"id": "flight-route", "title": "Find departure times and airport codes", "query": "Flights from Philadelphia to Harrisburg: scheduled and actual departure times", "table_id": "airline.Airlines", "witness": {"filters": [{"column_id": "ORIGIN", "value": "PHL"}, {"column_id": "DEST", "value": "MDT"}]}},
        {"id": "book-sales", "title": "Find book orders and quantities", "query": "Book sales orders, order dates, quantity and payment terms", "table_id": "book_publishing_company.sales", "witness": {"filters": [{"column_id": "payterms", "value": "Net 60"}, {"column_id": "stor_id", "value": "6380"}]}},
        {"id": "shipment-weight", "title": "Find shipments, dates and weights", "query": "Shipment weights, shipping dates, customer and truck identifiers", "table_id": "shipping.shipment", "witness": {"filters": [{"column_id": "truck_id", "value": 1}, {"column_id": "driver_id", "value": 23}]}},
    ]
    metadata = {"dataset": "BIRD train, three real database slices", "version": "2023-07 train / mirror 4d033eb86e648b20a6cad11fe1c51b46cc0e185d",
                "license": "CC BY-SA 4.0 (BIRD project terms)", "license_url": "https://bird-bench.github.io/",
                "candidate_scope": f"{len(tables)} declared tables across airline, publishing and shipping; projections and bounded row samples shown per table",
                "sample_policy": "Airlines: August13 route-stratified, max8 records for each of four declared routes. Other tables: first32 rowids, with explicit projections and airport lookup slice. Frozen before transformations.",
                "limitations": ["This is a custom demo corpus, not the full BIRD/TARGET benchmark.", "Source annotations label subsets of fields; full-query target recovery is not claimed.", "Published source tables can themselves contain example data; these are authentic BIRD bytes, not Studio-generated records.", "No arbitrary text-to-SQL; only user-confirmed read-only count witnesses."],
                "source_annotation_crosswalk": {"airline_flight": {"sqlite_rowid": 275314, "scheduled_departure": 1719, "actual_departure": 1722, "verified_from_database": True, "used_to_construct_serving_index": False}}}
    serving = {"id": "grounded-analytics", "metadata": metadata, "tables": tables, "examples": examples, "records": []}
    # Evaluation is constructed only after the serving corpus; no gold value is inserted into it.
    by_id = {t["id"].casefold(): t for t in tables}
    queries, seen = [], set()
    for filename in ("pure_concept_mapping_queries.json", "semantic_fuzzy_matching.json", "cell_value_matching_queries.json"):
        path = upstream / "benchmark_src/dataset_creation/bird" / filename
        for i, item in enumerate(json.loads(path.read_text())):
            database = item["db_id"]
            if database not in ("airline", "book_publishing_company", "shipping") or item["question"] in seen:
                continue
            targets = []
            for name in item.get("used_tables", []):
                table = by_id.get(f"{database}.{name}".casefold())
                if table: targets.append(table["id"])
            if not targets:
                continue
            seen.add(item["question"])
            cols, vals = [], []
            for gold in item.get("gold_columns", []):
                table = by_id.get(f"{database}.{gold['table']}".casefold())
                if not table: continue
                names = {c["id"].casefold(): c["id"] for c in table["columns"]}
                column = names.get(gold["column"].casefold())
                if not column: continue
                cols.append(f"{table['id']}::{column}")
                actual = {str(row["values"][column]): row["values"][column] for row in table["rows"] if row["values"][column] is not None}
                for value in item.get("matched_values", []):
                    if str(value) in actual:
                        vals.append({"table_id": table["id"], "column_id": column, "value": actual[str(value)]})
            qid = canonical_hash({"question": item["question"], "database": database})[:16]
            queries.append({"id": qid, "query": item["question"], "database": database, "split": "development" if int(qid[:4],16)%5==0 else "evaluation", "table_ids": targets, "column_ids": cols, "value_targets": vals, "label_coverage": "annotated_subset; value targets retained only where actual sampled source occurrences exist", "annotation_source": str(path.relative_to(upstream)), "annotation_index": i})
    evaluation = {"queries": queries, "metadata": {"label_policy": "Original partial BIRD task annotations; absent gold columns/values in the projection are not manufactured.", "guided_examples": "Authored task prompts; not used for aggregate evaluation.", "split_policy": "Question-content-hash modulo5 allocates development vs evaluation before any model runs."}}
    save_scenario("grounded-analytics", serving, evaluation)


def prepare_catalog(assets):
    tables, rows, pair_labels = [], [], []
    with zipfile.ZipFile(assets["amazon-google"]) as archive:
        for side in ("A", "B"):
            source = "Amazon" if side == "A" else "Google"
            with archive.open(f"table{side}.csv") as stream:
                for item in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
                    values = {k: (v if v != "" else None) for k,v in item.items() if k != "id"}
                    rows.append(_record("amazon-google.products", f"{side}_{item['id']}", values, side=side, name=source, original_id=item["id"]))
        for split in ("train", "valid", "test"):
            with archive.open(f"{split}.csv") as stream:
                for pair in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
                    pair_labels.append({"left_id": f"A_{pair['ltable_id']}", "right_id": f"B_{pair['rtable_id']}", "label": int(pair["label"]), "split": split})
    table = {"id": "amazon-google.products", "name": "Product listings", "columns": columns(["title", "manufacturer", "price"]), "rows": rows, "row_count": len(rows), "source_row_count": len(rows)}
    positive = sorted([p for p in pair_labels if p["split"] == "test" and p["label"] == 1], key=lambda p:(p["left_id"],p["right_id"]))
    guided = list(dict.fromkeys(p["left_id"] for p in positive))[:6]
    by_id = {r["id"]:r for r in rows}
    examples = [{"id": f"catalog-{rid}", "title": by_id[rid]["values"]["title"], "record_id": rid, "table_id": table["id"]} for rid in guided]
    metadata = {"dataset": "Amazon–Google structured product matching", "version": "DeepMatcher2018 experimental archive; SHA-pinned", "license": "Original dataset terms; no explicit data license declared in the upstream archive/index", "license_url": "https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md", "candidate_scope": f"All {len(rows)} combined source rows, excluding self at query time; cross-source filtering is a separate declared scope.", "attributes": ["title", "manufacturer", "price"], "label_counts": {split:sum(p["split"]==split for p in pair_labels) for split in ("train","valid","test")}, "limitations": ["Unannotated pairs are unknown, not proven negatives.", "The structured release excludes long descriptions and preserves only title, manufacturer and price.", "The experimental source sides compactly represent original records; do not assume every source-side identity is the untouched retailer export.", "Archive/data redistribution rights should be confirmed before a public artifact release; local acquisition retains upstream attribution."]}
    serving = {"id":"catalog-matching", "metadata":metadata, "tables":[table], "examples":examples, "records":[{**by_id[rid],"label":by_id[rid]["values"]["title"]} for rid in guided]}
    evaluation = {"pairs":pair_labels, "metadata":{"label_source":"Original train.csv/valid.csv/test.csv from pinned DeepMatcher archive", "guided_record_ids":guided, "heldout_policy":"Evaluate test-positive query rows excluding the six guided query IDs; use valid-positive queries for development selection. Rank against the same complete serving table.", "labels_complete":False}}
    save_scenario("catalog-matching",serving,evaluation)


def prepare_record_dataset(sid, assets):
    """Prepare a declared two-source CSV release through the shared intake validator."""
    from .record_import import MAX_SOURCE_BYTES, MAX_LABEL_BYTES, RecordImportSpec, build_record_payloads

    specification = scenario_specification(sid)
    layout = specification["preparation"]["records"]
    prefix = layout.get("prefix", "")
    if prefix and (prefix.startswith("/") or ".." in Path(prefix).parts or "\\" in prefix):
        raise ValueError("Record archive prefix must be a relative member directory.")
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    with zipfile.ZipFile(assets[layout["asset_id"]]) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Record archive has duplicate member names.")
        def read(name, limit):
            member = prefix + name
            if archive.getinfo(member).file_size > limit:
                raise ValueError("Record archive member exceeds the intake size limit.")
            return archive.read(member).decode("utf-8-sig")
        source_text = {side: read(f"table{side}.csv", MAX_SOURCE_BYTES) for side in ("A", "B")}
        combined = io.StringIO(newline="")
        writer = csv.writer(combined)
        writer.writerow(["left_id", "right_id", "label", "split"])
        for split in ("train", "valid", "test"):
            reader = csv.DictReader(io.StringIO(read(f"{split}.csv", MAX_LABEL_BYTES)), strict=True)
            if reader.fieldnames != ["ltable_id", "rtable_id", "label"]:
                raise ValueError("Record archive pair columns do not match the declared source format.")
            for pair in reader:
                writer.writerow([pair["ltable_id"], pair["rtable_id"], pair["label"], split])
    spec = RecordImportSpec(
        dataset_id=sid, title=specification["dataset"]["dataset"],
        left={"name": layout["source_names"]["A"], "filename": prefix + "tableA.csv",
              "csv_text": source_text["A"], "id_column": layout.get("id_column", "id")},
        right={"name": layout["source_names"]["B"], "filename": prefix + "tableB.csv",
               "csv_text": source_text["B"], "id_column": layout.get("id_column", "id")},
        fields=[{"id": name, "name": name, "left_column": name, "right_column": name} for name in layout["attributes"]],
        labels={"filename": "original-splits.csv", "csv_text": combined.getvalue(), "split_column": "split"},
    )
    prepared = build_record_payloads(spec)
    serving, evaluation = prepared["serving"], prepared["evaluation"]
    serving["metadata"].update(specification["dataset"], origin="real_acquired")
    evaluation["metadata"]["label_source"] = "Original train.csv, valid.csv, and test.csv in the pinned experimental archive."
    save_scenario(sid, serving, evaluation)


class _ArrayOnlyUnpickler(pickle.Unpickler):
    """Published artifact contains plain dicts and NumPy arrays; reject other classes."""
    def find_class(self, module, name):
        allowed = {("numpy","dtype"),("numpy","ndarray"),("numpy.core.multiarray","scalar"),("numpy.core.multiarray","_reconstruct"),("numpy._core.multiarray","scalar"),("numpy._core.multiarray","_reconstruct")}
        if (module,name) not in allowed:
            raise pickle.UnpicklingError(f"Disallowed class in split artifact: {module}.{name}")
        return super().find_class(module,name)


def prepare_prediction(assets):
    frame = pd.read_parquet(assets["diamonds"])
    if frame.shape != (53940,10) or "price" not in frame:
        raise ValueError("Unexpected diamonds schema")
    published = _ArrayOnlyUnpickler(io.BytesIO(assets["diamonds-canonical-split"].read_bytes())).load()
    task = published["task_metadata"]
    assert task["tid"] == 363631 and task["fold"] == task["repeat"] == 0
    arrays = published["simulation_artifacts"]
    original_train, original_test = arrays["y_val_idx"], arrays["y_test_idx"]
    assert not set(original_train) & set(original_test)
    assert set(original_train) | set(original_test) == set(range(len(frame)))
    for side in ("val","test"):
        assert np.array_equal(frame.iloc[arrays[f"y_{side}_idx"]].price.to_numpy(),arrays[f"y_{side}"])
    rng = np.random.default_rng(42)
    order = rng.permutation(original_train)
    fit, dev, test = order[:2048].tolist(), order[2048:2304].tolist(), rng.permutation(original_test)[:512].tolist()
    split = {"task_id":363631,"dataset_id":46923,"dataset_version":9,"repeat":0,"fold":0,"sample":0,"seed":42,"train_ids":fit,"development_ids":dev,"test_ids":test,"official_training_count":len(original_train),"official_test_count":len(original_test),"scope":"Bounded Studio slice:2048 fitting+256 development+512 test. Not a full TabArena result.","source":"Published TabArena LinearModel raw artifact for task363631 repeat0/fold0; indices and all targets validated against OpenML46923v9 parquet. Direct OpenML split endpoint unavailable at acquisition."}
    split["identity"] = canonical_hash(split)
    feature_names = [c for c in frame.columns if c != "price"]
    features = frame[feature_names]
    folder = DATA_ROOT / "prepared" / "prediction-readiness"
    folder.mkdir(parents=True,exist_ok=True)
    features.to_parquet(folder / "features.parquet",index=False)
    write_json(folder / "targets.json",{"target":"price","values":frame.price.to_list()})
    write_json(folder / "split.json",split)
    values = json.loads(features.iloc[test].to_json(orient="records"))
    rows = [_record("diamonds.features",f"diamonds:{index}",value,openml_row_id=index,split="test") for index,value in zip(test,values)]
    table = {"id":"diamonds.features","name":"Held-out diamond attributes","columns":columns(feature_names,{c: "category" if str(features[c].dtype)=="category" else "number" for c in feature_names}),"rows":rows,"row_count":len(rows),"source_row_count":len(frame)}
    examples = [{"id":f"diamond-{test[i]}","title":f"{v['carat']} carat · {v['cut']} cut · {v['color']} color","record_id":rows[i]["id"],"table_id":table["id"]} for i,v in enumerate(values[:8])]
    metadata = {"dataset":"TabArena diamonds","version":"OpenML46923 v9 / task363631","task_id":363631,"target":"price","target_name":"price","target_column":"price","unit":"USD","feature_names":feature_names,"license":"MIT License (OpenML dataset metadata)","license_url":"https://www.openml.org/d/46923","split":{k:v for k,v in split.items() if not k.endswith('_ids')},"split_identity":split["identity"],"counts":{"train":len(fit),"development":len(dev),"test":len(test)},"limitations":[split["scope"],"Targets are stored separately and never included in the serving table or model serialization.","A freely edited record has no observed target or measured per-record error.","Native predictor results describe complete prediction pipelines, not extracted embedding quality."]}
    serving = {"id":"prediction-readiness","metadata":metadata,"tables":[table],"records":[{**row,"label":ex['title']} for row,ex in zip(rows[:8],examples)],"examples":examples}
    evaluation = {"targets":{f"diamonds:{i}":int(frame.iloc[i].price) for i in test},"split":split,"metadata":{"target":"price","unit":"USD","label_policy":"Observed held-out price, separate from features; edited records have unknown truth."}}
    row_ids = [f"diamonds:{index}" for index in range(len(frame))]
    write_json(folder / "row_ids.json", {"values": row_ids})
    evaluation["row_ids"] = {part: [row_ids[i] for i in split[part + "_ids"]] for part in ("train", "development", "test")}
    evaluation["metadata"]["prediction_suite_support"] = "heldout_evaluation_only"
    extras = {name:{"path":file,"sha256":sha256(folder/file)} for name,file in [("features","features.parquet"),("targets","targets.json"),("split","split.json"),("row_ids","row_ids.json")]}
    save_scenario("prediction-readiness",serving,evaluation,extras=extras)



def prepare_airfoil(sid, assets):
    from . import regression
    with zipfile.ZipFile(assets["airfoil-self-noise"]) as archive:
        if archive.namelist() != ["airfoil_self_noise.dat"]:
            raise ValueError("Unexpected Airfoil archive members")
        values = np.loadtxt(io.BytesIO(archive.read("airfoil_self_noise.dat")))
    if values.shape != (1503,6) or not np.isfinite(values).all():
        raise ValueError("Unexpected Airfoil data schema")
    names = ["frequency_hz", "attack_angle_deg", "chord_length_m", "velocity_m_s", "displacement_thickness_m"]
    frame = pd.DataFrame(values[:,:5],columns=names)
    split = regression.group_split([tuple(row) for row in values[:,1:5]],42)
    split.update(group_columns=names[1:], protocol="studio-airfoil-settings-v1", source="UCI Airfoil Self-Noise; group split independent of OpenML task363612")
    metadata = scenario_specification(sid)["dataset"]
    row_ids = [f"airfoil:{i}" for i in range(len(frame))]
    serving,evaluation,split = regression.payloads(sid,metadata["dataset"],frame,values[:,5],row_ids,split,
        "scaled_sound_pressure", "dB", target_name="Scaled sound pressure", metadata=metadata)
    extras = regression.write_artifacts(DATA_ROOT/"prepared"/sid,frame,values[:,5],row_ids,"scaled_sound_pressure","dB",split)
    save_scenario(sid,serving,evaluation,extras=extras)

def prepare_all(*, offline=False, dataset_ids=None):
    """Prepare only requested registered packages, acquiring their declared sources."""
    selected = list(dict.fromkeys(dataset_id(sid) for sid in (SCENARIO_IDS if dataset_ids is None else dataset_ids)))
    if dataset_ids is None:
        selected = [sid for sid in selected if get_dataset(sid)["preparation_handler"] != "imported"]
    if not selected:
        raise ValueError("Choose at least one dataset to prepare.")
    sources = {sid: scenario_sources(sid) for sid in selected}
    handlers = {"analytics": prepare_analytics, "catalog": prepare_catalog, "prediction": prepare_prediction}
    descriptors = {sid: get_dataset(sid) for sid in selected}
    for sid, descriptor in descriptors.items():
        if descriptor["preparation_handler"] not in handlers:
            raise ValueError(f"Dataset {sid} is prepared through its import workflow.")
    assets = acquire(offline=offline, source_ids=list(dict.fromkeys(
        source["id"] for sid in selected for source in sources[sid]
    )))
    for sid in selected:
        handler = descriptors[sid]["preparation_handler"]
        format_id = scenario_specification(sid).get("preparation", {}).get("format")
        if handler == "catalog" and format_id == "record_csv_v1":
            prepare_record_dataset(sid, assets)
        elif handler == "prediction" and format_id == "airfoil_numeric_v1":
            prepare_airfoil(sid, assets)
        elif format_id is not None:
            raise ValueError(f"Unsupported preparation format: {format_id}")
        else:
            handlers[handler](assets)
