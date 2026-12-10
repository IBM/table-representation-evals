"""Live retrieval from serving data, with evaluation applied only after ranking."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from api.data import column_name, columns, get_record, get_table


ROOT = Path(__file__).resolve().parents[1]
INDEX_LIMIT = 8
TABLE_ROW_LIMIT = 64
VALUES_PER_COLUMN = 200
VALUE_CORPUS_LIMIT = 10000
_indexes: OrderedDict = OrderedDict()
_embedding_documents: dict[str, dict] = {}
_loaded_document_stores: set[tuple[str, str]] = set()
_index_lock = threading.RLock()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def serializers():
    from integration.tembed import serialization
    return serialization


def row_text(row: dict, table: dict, mode: str) -> str:
    values = {c["id"]: row["values"].get(c["id"]) for c in columns(table)}
    if mode == "values":
        return " | ".join("" if v is None else str(v) for v in values.values())
    return serializers().serialize_rows([values], list(values))[0]


def table_text(table: dict, mode: str) -> str:
    cols = [c["id"] for c in columns(table)]
    rows = [{c: r["values"].get(c) for c in cols} for r in table["rows"][:TABLE_ROW_LIMIT]]
    if mode == "values":
        return "\n".join(" | ".join("" if r[c] is None else str(r[c]) for c in cols) for r in rows)
    return serializers().serialize_table(rows, cols, max_rows=TABLE_ROW_LIMIT, format="markdown")


def candidates(payload: dict, level: str, table_id: str | None, mode: str,
               record_id: str | None = None, candidate_scope: str = "all") -> tuple[list[dict], dict]:
    tables = [get_table(payload, table_id)] if table_id else payload["tables"]
    result = []
    omitted_values = 0
    query_source = None
    generation = payload.get("metadata", {}).get("generation", {})
    partitioned = generation.get("candidate_policy") == "same_partition_cross_source"
    query_partition = None
    if record_id:
        _, query_row = get_record(payload, record_id, table_id)
        source = query_row.get("source")
        query_source = source.get("side", source.get("name")) if isinstance(source, dict) else source
        query_partition = query_row.get("partition")
    if partitioned and (level != "row" or candidate_scope != "cross_source" or query_partition not in ("train", "valid", "test")):
        raise ValueError("Constructed identity examples require a selected partitioned row and cross-source candidate scope.")
    if candidate_scope == "cross_source" and not query_source:
        raise ValueError("Cross-source scope requires a selected record with declared source provenance.")
    for table in tables:
        tid = str(table["id"])
        cols = columns(table)
        if level == "table":
            result.append({"id": tid, "table_id": tid, "level": level, "label": table.get("name", tid),
                           "text": table_text(table, mode), "values": {"rows": len(table["rows"]), "columns": len(cols)},
                           "sample_row_ids": [str(r["id"]) for r in table["rows"][:TABLE_ROW_LIMIT]]})
        elif level == "column":
            for c in cols:
                values = [r["values"].get(c["id"]) for r in table["rows"][:1000]]
                text = serializers().serialize_column(c["name"], values) if mode == "headers" else " | ".join(str(v) for v in values)
                result.append({"id": f"{tid}::{c['id']}", "table_id": tid, "column_id": c["id"], "level": level,
                               "label": f"{table.get('name', tid)} · {c['name']}", "text": text,
                               "values": {c["id"]: values[:12]}, "sample_count": len(values), "source_count": len(table["rows"])})
        elif level == "cell":
            for c in cols:
                distinct = OrderedDict()
                for row in table["rows"]:
                    value = row["values"].get(c["id"])
                    if value is None:
                        continue
                    key = json.dumps([type(value).__name__, value], ensure_ascii=False, allow_nan=False)
                    if key not in distinct:
                        if len(distinct) >= VALUES_PER_COLUMN:
                            omitted_values += 1
                            continue
                        distinct[key] = {"value": value, "row_ids": []}
                    distinct[key]["row_ids"].append(str(row["id"]))
                for key, item in distinct.items():
                    if len(result) >= VALUE_CORPUS_LIMIT:
                        omitted_values += len(item["row_ids"])
                        continue
                    value = item["value"]
                    result.append({"id": f"{tid}::{c['id']}::{digest(key)[:20]}", "table_id": tid, "column_id": c["id"],
                                   "row_id": item["row_ids"][0], "row_ids": item["row_ids"], "level": level,
                                   "label": str(value), "value": value, "values": {c["id"]: value},
                                   "text": serializers().serialize_value(c["name"], value) if mode == "headers" else str(value),
                                   "occurrence_count": len(item["row_ids"])})
        elif level == "row":
            for row in table["rows"]:
                if partitioned:
                    if row.get("partition") not in ("train", "valid", "test"):
                        raise ValueError("Constructed records require valid latent partitions.")
                    if row["partition"] != query_partition:
                        continue
                if record_id and str(row["id"]) == record_id:
                    continue
                source = row.get("source")
                source_domain = source.get("side", source.get("name")) if isinstance(source, dict) else source
                if candidate_scope == "cross_source" and source_domain == query_source:
                    continue
                values = row["values"]
                label = row.get("label") or next((str(v) for v in values.values() if v is not None), str(row["id"]))
                result.append({"id": str(row["id"]), "row_id": str(row["id"]), "table_id": tid, "level": level,
                               "label": label, "values": values, "source": row.get("source"), "text": row_text(row, table, mode)})
        else:
            raise ValueError("Unknown representation level.")
    if not result:
        raise ValueError("No eligible candidates remain in the declared scope.")
    return result, {"level": level, "tables": [str(t["id"]) for t in tables], "candidate_count": len(result),
                    "candidate_scope": candidate_scope, "self_match_excluded": bool(record_id and level == "row"),
                    "source_row_sample_limit": TABLE_ROW_LIMIT if level == "table" else 1000 if level == "column" else None,
                    "distinct_values_per_column_limit": VALUES_PER_COLUMN if level == "cell" else None,
                    "value_corpus_limit": VALUE_CORPUS_LIMIT if level == "cell" else None,
                    "omitted_value_occurrences": omitted_values,
                    "candidate_ids_hash": digest([r["id"] for r in result]),
                    **({"candidate_partition": query_partition, "partition_isolated": True} if partitioned else {})}


def recipe_metadata(recipe_id: str) -> dict:
    if recipe_id == "tarte":
        from workers.structural import recipe_metadata as structural_metadata
        metadata = structural_metadata(recipe_id)
    elif recipe_id == "tfidf":
        metadata = {"id": "tfidf", "label": "TF-IDF lexical control", "kind": "lexical",
                    "implementation": "sklearn.feature_extraction.text.TfidfVectorizer",
                    "scikit_learn_version": version("scikit-learn"), "scipy_version": version("scipy"), "numpy_version": version("numpy"),
                    "configuration": {"ngram_range": [1, 2], "sublinear_tf": True, "lowercase": True, "norm": "l2", "token_pattern": r"(?u)\b\w+\b"},
                    "fit_scope": "Serving candidate text only; no query or evaluation labels in vocabulary fitting."}
    elif recipe_id == "exact":
        metadata = {"id": "exact", "label": "Exact relational control", "kind": "exact", "implementation": "typed multiset equality v1"}
    else:
        from workers.encoders import recipe_metadata as get_metadata
        metadata = get_metadata(recipe_id)
    # Checkpoint identities alone cannot identify vectors produced by edited
    # worker/index code. Keep these fingerprints independent of Git/UI changes.
    return dict(metadata, search_implementation_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@contextmanager
def _disk_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_documents(directory: Path, model_key: str) -> dict:
    manifest = directory / f"{model_key}.json"
    matrix_path = directory / f"{model_key}.npz"
    if not manifest.exists() or not matrix_path.exists():
        return {}
    try:
        meta = json.loads(manifest.read_text())
        if meta["recipe_hash"] != model_key or meta["matrix_sha256"] != _file_hash(matrix_path):
            return {}
        with np.load(matrix_path, allow_pickle=False) as arrays:
            keys, vectors = arrays["keys"].tolist(), arrays["vectors"]
        if vectors.ndim != 2 or len(keys) != vectors.shape[0] or not np.isfinite(vectors).all():
            return {}
        return {key: {"vector": vectors[i], "input": meta["inputs"][key]} for i, key in enumerate(keys)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _save_documents(directory: Path, model_key: str, documents: dict):
    with _disk_lock(directory / f"{model_key}.lock"):
        merged = _load_documents(directory, model_key)
        merged.update(documents)
        keys = sorted(merged)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            np.savez_compressed(stream, keys=np.asarray(keys, dtype="U64"), vectors=np.asarray([merged[k]["vector"] for k in keys], dtype=np.float32))
            matrix_temp = Path(stream.name)
        meta = {"schema_version": "1.0", "recipe_hash": model_key, "matrix_sha256": _file_hash(matrix_temp),
                "inputs": {key: merged[key]["input"] for key in keys}}
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
            json.dump(meta, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            manifest_temp = Path(stream.name)
        matrix_temp.replace(directory / f"{model_key}.npz")
        manifest_temp.replace(directory / f"{model_key}.json")


def _tfidf_index(texts: list[str], directory: Path, index_key: str) -> tuple[dict, bool]:
    config = dict(ngram_range=(1, 2), sublinear_tf=True, lowercase=True, norm="l2", token_pattern=r"(?u)\b\w+\b")
    manifest = directory / f"tfidf-{index_key}.json"
    matrix_path = directory / f"tfidf-{index_key}.npz"
    with _disk_lock(directory / f"tfidf-{index_key}.lock"):
        try:
            saved = json.loads(manifest.read_text())
            if saved["index_key"] != index_key or saved["matrix_sha256"] != _file_hash(matrix_path):
                raise ValueError("TF-IDF cache identity mismatch.")
            matrix = sparse.load_npz(matrix_path)
            if matrix.shape != (len(texts), len(saved["vocabulary"])) or not np.isfinite(matrix.data).all():
                raise ValueError("Invalid cached TF-IDF matrix.")
            vectorizer = TfidfVectorizer(vocabulary=saved["vocabulary"], **config)
            vectorizer.fit(["__studio_cache_initialization__"])
            vectorizer.idf_ = np.asarray(saved["idf"], dtype=np.float64)
            if not np.isfinite(vectorizer.idf_).all():
                raise ValueError("Invalid cached IDF weights.")
            metadata = dict(recipe_metadata("tfidf"), persistent_index_cache=True, disk_cache_hit=True,
                            persistent_cache_key=index_key, persistent_cache_format="SciPy sparse NPZ plus JSON vocabulary/IDF; no pickle")
            return {"matrix": matrix, "vectorizer": vectorizer, "metadata": metadata, "key": index_key}, True
        except (OSError, ValueError, KeyError, TypeError):
            vectorizer = TfidfVectorizer(**config)
            matrix = vectorizer.fit_transform(texts)
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as stream:
                matrix_temp = Path(stream.name)
            sparse.save_npz(matrix_temp, matrix)
            saved = {"index_key": index_key, "matrix_sha256": _file_hash(matrix_temp),
                     "vocabulary": {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}, "idf": vectorizer.idf_.tolist()}
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
                json.dump(saved, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                manifest_temp = Path(stream.name)
            matrix_temp.replace(matrix_path)
            manifest_temp.replace(manifest)
            metadata = dict(recipe_metadata("tfidf"), persistent_index_cache=True, disk_cache_hit=False,
                            persistent_cache_key=index_key, persistent_cache_format="SciPy sparse NPZ plus JSON vocabulary/IDF; no pickle")
            return {"matrix": matrix, "vectorizer": vectorizer, "metadata": metadata, "key": index_key}, False


def _index(texts: list[str], recipe_id: str, identity: dict, artifact_root: Path | None = None) -> tuple[dict, bool, float]:
    index_key = digest({"texts": texts, "recipe": identity})
    start = time.perf_counter()
    directory = (artifact_root or Path(os.environ.get("TEMBED_ARTIFACT_ROOT", ROOT / "artifacts")) / "studio") / "indexes"
    directory.mkdir(parents=True, exist_ok=True)
    with _index_lock:
        if index_key in _indexes:
            value = _indexes.pop(index_key)
            _indexes[index_key] = value
            return value, True, (time.perf_counter() - start) * 1000
        if recipe_id == "tfidf":
            value, disk_reused = _tfidf_index(texts, directory, index_key)
        else:
            from workers.encoders import encode_texts
            model_key = digest(identity)
            documents = _embedding_documents.setdefault(model_key, {})
            disk_loaded = 0
            store_key = (str(directory.resolve()), model_key)
            if store_key not in _loaded_document_stores:
                with _disk_lock(directory / f"{model_key}.lock"):
                    restored = _load_documents(directory, model_key)
                documents.update(restored)
                disk_loaded = len(restored)
                _loaded_document_stores.add(store_key)
            text_keys = [digest(text) for text in texts]
            missing = list(dict.fromkeys(key for key in text_keys if key not in documents))
            text_for_key = dict(zip(text_keys, texts))
            encoded_metadata = {"recipe": identity, "cold_start": False}
            if missing:
                encoded = encode_texts([text_for_key[key] for key in missing], recipe_id=recipe_id, role="document")
                vectors = np.asarray(encoded["embeddings"], dtype=np.float32)
                if vectors.ndim != 2 or vectors.shape[0] != len(missing) or not np.isfinite(vectors).all() or (identity.get("dimension") and vectors.shape[1] != identity["dimension"]):
                    raise ValueError("Encoder returned invalid or non-finite candidate vectors.")
                inputs = encoded["metadata"].get("inputs", [])
                for i, key in enumerate(missing):
                    documents[key] = {"vector": vectors[i], "input": inputs[i] if i < len(inputs) else {"serialized_text": text_for_key[key]}}
                encoded_metadata = {k: v for k, v in encoded["metadata"].items() if k != "inputs"}
                _save_documents(directory, model_key, documents)
            matrix = np.asarray([documents[key]["vector"] for key in text_keys], dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(texts) or not np.isfinite(matrix).all():
                raise ValueError("Encoder returned invalid or non-finite candidate vectors.")
            matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            metadata = dict(encoded_metadata, input_count=len(texts), newly_encoded_count=len(missing),
                            document_cache_reused_count=len(texts) - len(missing),
                            disk_restored_document_count=disk_loaded, persistent_document_cache=True,
                            persistent_cache_key=model_key, persistent_cache_format="NPZ arrays (allow_pickle=False) plus verified JSON input metadata",
                            inputs=[dict(documents[text_key]["input"], input_index=i) for i, text_key in enumerate(text_keys)])
            value = {"matrix": matrix, "metadata": metadata, "key": index_key}
        _indexes[index_key] = value
        while len(_indexes) > INDEX_LIMIT:
            _indexes.popitem(last=False)
        return value, disk_reused if recipe_id == "tfidf" else False, (time.perf_counter() - start) * 1000


def input_artifact(metadata: dict, artifact_root: Path | None = None) -> dict:
    """Keep large exact token traces addressable without sending them every poll."""
    inputs = metadata.get("inputs")
    if not inputs:
        return dict(metadata)
    encoded = json.dumps({"schema_version": "1.0", "inputs": inputs}, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    sha = hashlib.sha256(encoded).hexdigest()
    directory = (artifact_root or Path(os.environ.get("TEMBED_ARTIFACT_ROOT", ROOT / "artifacts")) / "studio") / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{sha}.json"
    if not target.exists() or _file_hash(target) != sha:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            stream.write(encoded)
            temporary = Path(stream.name)
        temporary.replace(target)
    return dict({k: v for k, v in metadata.items() if k != "inputs"},
                inputs_artifact={"sha256": sha, "count": len(inputs), "url": f"/api/inputs/{sha}", "bytes": len(encoded)},
                inputs_omission="Full corpus token traces retained in a content-addressed input artifact. Returned candidates retain exact model-visible inputs in run evidence.")


def rank(objects: list[dict], query: str, recipe_id: str, k: int, artifact_root: Path | None = None) -> tuple[dict, dict]:
    identity = recipe_metadata(recipe_id)
    texts = [obj["text"] for obj in objects]
    index, reused, index_ms = _index(texts, recipe_id, identity, artifact_root)
    start = time.perf_counter()
    if recipe_id == "tfidf":
        q = index["vectorizer"].transform([query])
        query_meta = {"actual_inputs": [query], "nonzero_terms": int(q.nnz)}
        encode_ms = (time.perf_counter() - start) * 1000
        start_search = time.perf_counter()
        scores = (q @ index["matrix"].T).toarray()[0]
    else:
        from workers.encoders import encode_texts
        encoded = encode_texts([query], recipe_id=recipe_id, role="query")
        q = np.asarray(encoded["embeddings"], dtype=np.float32)
        if q.ndim != 2 or q.shape[0] != 1 or not np.isfinite(q).all():
            raise ValueError("Encoder returned an invalid query vector.")
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        query_meta = encoded["metadata"]
        encode_ms = (time.perf_counter() - start) * 1000
        start_search = time.perf_counter()
        scores = (q @ index["matrix"].T)[0]
    order = sorted(range(len(objects)), key=lambda i: (-float(scores[i]), objects[i]["id"]))[:k]
    ranked = [dict({key: val for key, val in objects[i].items() if key != "text"}, rank=rank + 1, score=float(scores[i]))
              for rank, i in enumerate(order)]
    search_ms = (time.perf_counter() - start_search) * 1000
    index_metadata = input_artifact(index["metadata"], artifact_root)
    result = {"recipe_id": recipe_id, "label": identity.get("label", recipe_id), "kind": "retrieval", "status": "completed",
              "duration_ms": index_ms + encode_ms + search_ms, "query": query, "ranked_items": ranked,
              "candidate_count": len(objects), "metadata": {"recipe": identity, "index": index_metadata, "query": query_meta,
              "index_reused": reused, "index_content_hash": index["key"], "tie_break": "Ascending stable object ID after descending score.",
              "phases_ms": {"index_lookup_or_build": index_ms, "query_encode": encode_ms, "search": search_ms}}, "metrics": None}
    evidence = {"query": query, "query_metadata": query_meta, "candidate_serializations": [{"id": objects[i]["id"], "text": texts[i]} for i in order],
                "corpus_text_hash": digest(texts), "corpus_count": len(texts),
                "corpus_input_metadata": index_metadata,
                "candidate_model_inputs": [dict(index["metadata"]["inputs"][i], object_id=objects[i]["id"]) for i in order] if index["metadata"].get("inputs") else [],
                "candidate_input_preview_rule": "Actual serialized/tokenized inputs for returned candidates; full corpus retained as a content-addressed artifact."}
    return result, evidence


def _benchmark_metrics():
    from integration.tembed.source import resolve_source
    source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
    path = Path(source.root) / "benchmark_src/utils/benchmark_metrics.py"
    spec = importlib.util.spec_from_file_location("studio_upstream_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_ranking(result: dict, evaluation: dict, query_id: str | None, level: str, k: int) -> dict:
    """Attach reference annotations only after all retrieval computations."""
    evidence = {"available": False, "query_id": query_id, "meaning": "Unannotated candidates are unknown, not proven negatives.",
                "reason": evaluation.get("reason")}
    if not query_id:
        return evidence
    relevance = evaluation.get("relevance", {}).get(query_id, {})
    if not relevance:
        annotated_query = next((q for q in evaluation.get("queries", []) if str(q.get("id")) == query_id), None)
        if annotated_query:
            relevance = {"table": annotated_query.get("table_ids", []), "column": annotated_query.get("column_ids", []), "cell": []}
            for target in annotated_query.get("value_targets", []):
                if isinstance(target, dict) and all(key in target for key in ("table_id", "column_id", "value")):
                    key = json.dumps([type(target["value"]).__name__, target["value"]], ensure_ascii=False, allow_nan=False)
                    relevance["cell"].append(f"{target['table_id']}::{target['column_id']}::{digest(key)[:20]}")
            evidence["label_coverage"] = annotated_query.get("label_coverage")
            evidence["annotation_source"] = annotated_query.get("annotation_source")
    if isinstance(relevance, list):
        positives = relevance if level == "row" else []
    else:
        positives = relevance.get(level, relevance.get("positive_ids", []))
    negatives = []
    for pair in evaluation.get("pairs", []):
        left = str(pair.get("left_id", pair.get("ltable_id", "")))
        right = str(pair.get("right_id", pair.get("rtable_id", "")))
        other = right if left == query_id else left if right == query_id else None
        if other is None or level != "row":
            continue
        if pair.get("label") in (1, True, "match", "positive"):
            positives = list(positives) + [other]
        elif pair.get("label") in (0, False, "nonmatch", "negative"):
            negatives.append(other)
    positives = sorted(set(str(p) for p in positives))
    negative_set = set(negatives)
    for item in result["ranked_items"]:
        item["annotation"] = "positive" if item["id"] in positives else "negative" if item["id"] in negative_set else "unknown"
    if positives:
        cutoffs = tuple(sorted(set([v for v in (1, 3, 5, 10, 50) if v <= k] + [k])))
        metrics = _benchmark_metrics().compute_testcase_metrics(positives, [r["id"] for r in result["ranked_items"]], cutoffs)
        result["metrics"] = dict(metrics, relevant_count=len(positives), retrieved_list_cutoff=k, scope="This annotated query and declared candidate universe.",
                                 implementation="TEmBed compute_testcase_metrics; MAP here is this query's AP at the returned-list cutoff.")
        evidence.update(available=True, positive_ids=positives, negative_ids=negatives, provenance=evaluation.get("metadata", evaluation.get("provenance", {})))
    elif (evaluation.get("metadata", {}).get("generation", {}).get("label_policy") == "preserves"
          and evaluation.get("metadata", {}).get("labels_complete") is True and negatives):
        evidence.update(reason="This constructed query has no matching candidate in its partition. Recall and reciprocal rank are unscored; ranking does not establish a no-match decision.",
                        positive_ids=[], negative_ids=negatives, unmatched=True,
                        provenance=evaluation.get("metadata", {}))
    return evidence
