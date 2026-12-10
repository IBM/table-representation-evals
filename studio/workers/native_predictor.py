"""Bounded TabDPT inference using the verified benchmark's native adapter.

The public facade is pickleable: artifacts contain training inputs/configuration,
not a duplicated model checkpoint. A persistent child process loads the verified
checkpoint and retains fitted context. All labels passed here are training labels.
"""

from __future__ import annotations

import atexit
from workers.processes import ModelPool
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_POOL = None
_LOCK = RLock()
_FITTED = {}


def implementation_hash() -> str:
    """Bind fitted contexts to the native adapter wrapper and process protocol."""
    digest = hashlib.sha256()
    for filename in ("native_predictor.py", "processes.py"):
        digest.update(filename.encode() + b"\0")
        digest.update(hashlib.sha256((ROOT / "workers" / filename).read_bytes()).digest())
    return digest.hexdigest()


def native_metadata() -> dict:
    path = ROOT / "manifests/native-predictor.json"
    if not path.exists():
        return {"recipe_id": "tabdpt", "available": False}
    spec = json.loads(path.read_text())
    weight = ROOT / "artifacts/models/tabdpt" / spec["filename"]
    try:
        runtime_package_version = version(spec["package"])
    except PackageNotFoundError:
        runtime_package_version = None
    return {**spec, "available": weight.is_file(), "checkpoint_path": str(weight), "implementation_hash": implementation_hash(),
            "runtime_package_version": runtime_package_version,
            "native_prediction": True, "embedding_quality_claim": False,
            "adapter": "shared TEmBed TabDPTEmbedder + bounded public prediction arguments"}


def recipe_identity(metadata: dict | None = None) -> dict:
    """Compare inference semantics without local paths, availability or timings."""
    metadata = native_metadata() if metadata is None else metadata
    keys = ("repository", "revision", "filename", "weights_sha256", "package", "package_version",
            "runtime_package_version", "context_size", "n_ensembles", "batch_size", "seed",
            "device", "compile", "implementation_hash")
    return {key: metadata.get(key) for key in keys}


class _BoundedRegressor:
    def __init__(self, estimator, spec):
        self.estimator, self.spec = estimator, spec

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator.predict(X, n_ensembles=self.spec["n_ensembles"],
                                      context_size=self.spec["context_size"],
                                      batch_size=self.spec["batch_size"], seed=self.spec["seed"])


def _execute(action, identity, frame, labels, features=None):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from integration.tembed.serialization import upstream_utils
    from integration.tembed.source import resolve_source
    upstream_utils()  # Set the single, explicit upstream import boundary.
    from benchmark_approaches_src.tabdpt.approach import TabDPTEmbedder
    from omegaconf import OmegaConf
    from tabdpt import TabDPTRegressor
    import torch

    torch.set_num_threads(int(os.environ.get("TEMBED_TORCH_THREADS", "4")))
    # Pandas 3 defaults text columns to StringDtype; the pinned upstream adapter
    # recognizes object/category dtypes. Normalize only the dtype at this boundary.
    def compatible_frame(value):
        result = value.copy(deep=True)
        for column in result.columns:
            if pd.api.types.is_string_dtype(result[column].dtype):
                result[column] = result[column].astype(object)
        return result
    frame = compatible_frame(frame)
    if features is not None:
        features = compatible_frame(features)
    spec = native_metadata()
    fit_ms = 0.0
    if identity not in _FITTED:
        if not spec["available"]:
            raise FileNotFoundError("Pinned TabDPT checkpoint is not available; run model preparation.")
        weight = Path(spec["checkpoint_path"])
        with weight.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["weights_sha256"]:
            raise RuntimeError("TabDPT checkpoint hash mismatch.")
        source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
        cfg = OmegaConf.create({"project_root": source.root, "approach": {
            "approach_name": "tabdpt", "module_path": "approaches/benchmark_approaches_src/tabdpt",
            "device": spec["device"], "context_size": spec["context_size"], "use_retrieval": False,
        }})
        adapter = TabDPTEmbedder(cfg)
        # The upstream adapter's public predictive component consumes this
        # estimator; set it explicitly so weights/version cannot auto-upgrade.
        estimator = TabDPTRegressor(device=spec["device"], compile=False, use_flash=False,
                                    model_weight_path=str(weight), verbose=False,
                                    context_reduction="subsample")
        adapter._regressor = _BoundedRegressor(estimator, spec)
        start = perf_counter()
        adapter.load_predictive_ml_model(frame, labels, "regression", {})
        fit_ms = (perf_counter() - start) * 1000
        _FITTED[identity] = adapter
    if action == "fit":
        return {"metadata": {**spec, "fit_ms": round(fit_ms, 3), "training_rows": len(frame),
                             "training_identity": identity, "worker_pid": os.getpid()}}
    start = perf_counter()
    result = np.asarray(_FITTED[identity].predict_test_cases(features, "regression"), dtype=float)
    if result.shape != (len(features),) or not np.isfinite(result).all():
        raise RuntimeError("Native predictor returned invalid output.")
    return {"predictions": result, "metadata": {**spec, "fit_ms": round(fit_ms, 3),
            "predict_ms": round((perf_counter() - start) * 1000, 3), "training_rows": len(frame),
            "training_identity": identity, "worker_pid": os.getpid()}}


def _call(*args):
    global _POOL
    if os.environ.get("TEMBED_NATIVE_IN_PROCESS") == "1":
        with _LOCK:
            return _execute(*args)
    with _LOCK:
        if _POOL is None:
            _POOL = ModelPool()
        pool = _POOL
    return pool.call(_execute, *args)


class NativePredictor:
    def __init__(self, target_name: str = "price"):
        self.target_name = target_name
        self.train_frame = None
        self.train_labels = None
        self.identity = None
        self.metadata = native_metadata()

    def fit(self, train_df: pd.DataFrame, train_labels):
        if self.target_name in train_df.columns:
            raise ValueError("Target must not occur among native predictor features.")
        if len(train_df) != len(train_labels) or not len(train_df):
            raise ValueError("Training features and labels must be nonempty and aligned.")
        self.train_frame = train_df.copy(deep=True)
        self.train_labels = pd.Series(np.asarray(train_labels, dtype=float)).copy()
        if not np.isfinite(self.train_labels).all():
            raise ValueError("Training targets must be finite.")
        material = self.train_frame.to_json(orient="split", double_precision=15) + self.train_labels.to_json(double_precision=15)
        material += json.dumps(recipe_identity(), sort_keys=True)
        self.identity = hashlib.sha256(material.encode()).hexdigest()
        result = _call("fit", self.identity, self.train_frame, self.train_labels)
        self.metadata = result["metadata"]
        return self

    def predict(self, features: pd.DataFrame):
        if self.train_frame is None:
            raise ValueError("Native predictor is not fitted.")
        if recipe_identity(self.metadata) != recipe_identity():
            raise ValueError("Native prediction configuration or runtime changed after fitting. Refit and reevaluate the artifact.")
        if list(features.columns) != list(self.train_frame.columns):
            raise ValueError("Prediction feature names/order differ from fitted features.")
        if self.target_name in features.columns:
            raise ValueError("Target cannot enter prediction inputs.")
        result = _call("predict", self.identity, self.train_frame, self.train_labels, features.copy(deep=True))
        self.metadata = result["metadata"]
        return result["predictions"]


def shutdown_native_worker():
    global _POOL
    with _LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


atexit.register(shutdown_native_worker)
