"""Serve fitted, hash-verified prediction artifacts with isolated ground truth."""

from __future__ import annotations

from functools import lru_cache
import atexit
from workers.processes import ModelPool
import json
import math
import hashlib
import inspect
import os
from threading import RLock
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from .store import DATA_ROOT, DataUnavailable, benchmark_provenance, load_evaluation, load_scenario, sha256, verified_artifact

FOLDER = DATA_ROOT / "prepared" / "prediction-readiness"
RECIPE_NAMES = {"raw-xgb":"Raw features + XGBoost", "minilm-xgb":"MiniLM embeddings + XGBoost", "tabdpt":"Native TabDPT"}
_POOL = None
_POOL_LOCK = RLock()


def _close_nested_workers():
    # multiprocessing runs its finalizers before joining remaining children;
    # ordinary atexit handlers run too late for nested executor pools.
    from workers import encoders, native_predictor
    for module in (encoders, native_predictor):
        pool = getattr(module, "_POOL", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            module._POOL = None


def _initialize_prediction_worker():
    from multiprocessing.util import Finalize
    Finalize(None, _close_nested_workers, exitpriority=20)


def model_manifest():
    path = FOLDER / "models" / "evaluation.json"
    if not path.exists(): return {"recipes":{}, "status":"unavailable"}
    verified = verified_artifact("prediction-readiness", "models")
    if verified != path.resolve():
        raise DataUnavailable("Prediction evidence path differs from the fitted artifact directory.")
    manifest = json.loads(verified.read_text())
    if manifest.get("schema_version") != 2:
        raise DataUnavailable("Historical prediction evidence requires its original checkout. Fit new artifacts for this Studio version.")
    if manifest.get("benchmark", {}).get("source_hash") != benchmark_provenance()["source_hash"]:
        raise DataUnavailable("Prediction artifacts use different benchmark source; refit in a new artifact directory before inference.")
    return manifest


def encoder_identity():
    from workers.encoders import recipe_metadata
    from integration.tembed.serialization import serialize_rows
    from integration.tembed.source import resolve_source
    metadata = recipe_metadata("minilm")
    keys = ("repository", "revision", "weights_sha256", "files_sha256", "device", "dimension", "max_seq_length", "input_prefix", "normalization", "serialization_provider", "sentence_transformers_version", "transformers_version", "torch_version", "worker_protocol", "implementation_hash")
    source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
    return {"encoder": {k:metadata.get(k) for k in keys}, "serialization_function_sha256":hashlib.sha256(inspect.getsource(serialize_rows).encode()).hexdigest(), "benchmark_source_hash":source.source_hash}


def _check_native_recipe(spec):
    from workers.native_predictor import native_metadata, recipe_identity
    current = native_metadata()
    if recipe_identity(spec.get("configuration", {}).get("native", {})) != recipe_identity(current):
        raise DataUnavailable("Native prediction configuration or runtime differs from the fitted artifact; refit the native pipeline.")
    if not current.get("available"):
        raise DataUnavailable("Native prediction checkpoint is missing; prepare the TabDPT checkpoint before using this pipeline.")


def recipes():
    measured = model_manifest().get("recipes", {})
    result = []
    for rid, label in RECIPE_NAMES.items():
        spec = measured.get(rid)
        reason = None
        if spec is None:
            reason = "Run scripts/train_prediction.py to fit and evaluate this pipeline."
        elif not (FOLDER / "models" / spec["artifact"]).is_file():
            reason = "The fitted model file is missing; refit this pipeline."
        elif rid == "tabdpt":
            try:
                _check_native_recipe(spec)
            except DataUnavailable as exc:
                reason = str(exc)
        result.append({"id": rid, "label": label, "kind": "predictor", "operations": ["predict"], "levels": ["row"],
                       "available": reason is None,
                       "description": "Fitted on an isolated 2048-row training slice; assessed on separate development and held-out rows.",
                       "reason": reason, "metadata": spec or {}})
    return result


def error_distribution(recipe_id):
    """Summarize actual held-out outputs, separately from current-row inference."""
    manifest=model_manifest()
    reference=manifest['recipes'][recipe_id]['prediction_artifacts']['test']
    path=FOLDER/'models'/reference['path']
    if sha256(path)!=reference['sha256']:
        raise DataUnavailable('Saved prediction evidence has changed; distribution withheld.')
    saved=json.loads(path.read_text())
    if saved['split_identity']!=manifest['split_identity'] or saved['recipe_id']!=recipe_id:
        raise DataUnavailable('Saved prediction evidence identity differs from its fitted recipe.')
    errors=np.array([abs(r['actual']-r['prediction']) for r in saved['records']],dtype=float)
    if len(errors)!=manifest['counts']['test'] or not np.isfinite(errors).all():
        raise DataUnavailable('Saved prediction error distribution is incomplete or non-finite.')
    edges=[0,250,500,1000,2000,5000,10000,max(10001,float(np.ceil(errors.max()/1000)*1000))]
    counts,_=np.histogram(errors,bins=edges)
    return {'kind':'absolute_error','split':'held_out_test','count':len(errors),'unit':'USD',
            'bins':[{'lower':edges[i],'upper':edges[i+1],'count':int(count),'upper_inclusive':i==len(counts)-1} for i,count in enumerate(counts)],
            'quantiles':{str(q):float(np.quantile(errors,q)) for q in (.0,.25,.5,.75,.9,.95,1.)},
            'source_sha256':reference['sha256'],'split_identity':manifest['split_identity'],
            'meaning':'Aggregate absolute error over the frozen held-out experiment; does not describe an edited record.'}


@lru_cache(maxsize=6)
def _read_model(path, digest):
    return joblib.load(path)


def _artifact(recipe_id):
    manifest=model_manifest()
    if recipe_id not in RECIPE_NAMES or recipe_id not in manifest.get("recipes",{}):
        raise DataUnavailable(f"Prediction recipe {recipe_id} has no measured fitted artifact.")
    spec=manifest["recipes"][recipe_id]
    if recipe_id == "tabdpt":
        _check_native_recipe(spec)
    path=FOLDER / "models" / spec["artifact"]
    if not path.exists() or sha256(path)!=spec["artifact_sha256"]:
        raise DataUnavailable(f"Prediction artifact {recipe_id} is missing or changed.")
    if sha256(FOLDER / "split.json")!=manifest["split_sha256"]:
        raise DataUnavailable("Prediction split differs from the fitted artifacts.")
    if sha256(FOLDER / "features.parquet")!=manifest["features_sha256"]:
        raise DataUnavailable("Prediction features differ from the fitted artifacts.")
    if recipe_id == "minilm-xgb" and spec["configuration"].get("encoder_identity") != encoder_identity():
        raise DataUnavailable("Prediction encoder or serialization differs from the fitted artifact; refit the embedding pipeline.")
    return _read_model(str(path),spec["artifact_sha256"]),spec,manifest


def _predict_features_local(recipe_id, frame):
    """Internal numeric inference; does not load observed test targets."""
    model,spec,manifest=_artifact(recipe_id)
    if list(frame.columns)!=manifest["feature_names"] or "price" in frame.columns:
        raise ValueError("Prediction features must exactly match the fitted target-free schema.")
    evidence={}
    if recipe_id=="minilm-xgb":
        from integration.tembed.serialization import serialize_rows
        from workers.encoders import encode_texts
        texts=serialize_rows(json.loads(frame.to_json(orient="records")),columns=list(frame.columns))
        encoded=encode_texts(texts,"minilm",role="document")
        value=model.predict(encoded["embeddings"])
        evidence={"encoder":encoded["metadata"],"serialized_inputs":texts}
    else:
        value=model.predict(frame)
        if recipe_id=="tabdpt":evidence={"native":model.metadata}
    value=np.asarray(value,dtype=float)
    if value.shape!=(len(frame),) or not np.isfinite(value).all():
        raise RuntimeError("Prediction pipeline produced invalid outputs")
    return value,evidence,spec,manifest


def predict_features(recipe_id, frame):
    """Keep XGBoost artifact/native-library loading out of API process threads.

    The worker retains fitted artifacts. Its encoder/native calls use their own
    separately spawned model processes, preserving incompatible runtime boundaries.
    """
    global _POOL
    if os.environ.get("TEMBED_PREDICTION_IN_PROCESS") == "1":
        return _predict_features_local(recipe_id, frame)
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ModelPool(initializer=_initialize_prediction_worker)
        pool = _POOL
    return pool.call(_predict_features_local, recipe_id, frame.copy(deep=True))


def shutdown_prediction_worker():
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


atexit.register(shutdown_prediction_worker)


def predict(record_id, recipe_ids, feature_overrides=None):
    payload=load_scenario("prediction-readiness")
    table=payload["tables"][0]
    records={r["id"]:r for r in table["rows"]}
    if record_id not in records:raise ValueError(f"Unknown held-out record: {record_id}")
    values=dict(records[record_id]["values"])
    overrides=feature_overrides or {}
    unknown=set(overrides)-set(values)
    if unknown:raise ValueError(f"Unknown or forbidden prediction fields: {sorted(unknown)}")
    for key,value in overrides.items():
        if isinstance(values[key],(int,float)):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f"{key} requires a finite number")
        elif not isinstance(value,str) or len(value)>100:
            raise ValueError(f"{key} requires a short string")
        values[key]=value
    names=[c["id"] for c in table["columns"]]
    assert "price" not in names
    frame=pd.DataFrame([values],columns=names)
    what_if=bool(overrides)
    result=[]
    for rid in recipe_ids:
        started=perf_counter()
        try:
            preds,evidence,spec,manifest=predict_features(rid,frame)
            value=float(preds[0])
            metrics=dict(spec['metrics'])
            try:
                metrics['error_distribution']=error_distribution(rid)
            except (OSError,KeyError,DataUnavailable) as exc:
                metrics['error_distribution_unavailable']=str(exc)
            result.append({"recipe_id":rid,"label":RECIPE_NAMES[rid],"kind":"prediction","status":"completed","duration_ms":round((perf_counter()-started)*1000,3),"prediction":value,"actual":None,"error":None,"absolute_error":None,"unit":"USD","record_id":record_id,"features":values,"what_if":what_if,"metrics":metrics,"metadata":{"artifact_sha256":spec["artifact_sha256"],"split_identity":manifest["split_identity"],"recipe":spec["configuration"],"inference":evidence,"truth_policy":"Observed target loaded only after inference for evaluation; edited records have no known target.","native_prediction":rid=="tabdpt","embedding_quality_claim":rid=="minilm-xgb"}})
        except Exception as exc:
            result.append({"recipe_id":rid,"label":RECIPE_NAMES.get(rid,rid),"kind":"prediction","status":"failed","duration_ms":round((perf_counter()-started)*1000,3),"metadata":{"reason":str(exc)}})
    if not what_if:
        try:
            actual = load_evaluation("prediction-readiness")["targets"][record_id]
            for item in result:
                if item["status"] == "completed":
                    item.update(actual=actual, error=item["prediction"]-actual, absolute_error=abs(item["prediction"]-actual))
        except Exception as exc:
            for item in result:
                item["metadata"]["evaluation_unavailable"] = str(exc)
    return result
