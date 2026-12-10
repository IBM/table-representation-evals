"""JSON-line worker entry point for the isolated, pinned TARTE environment."""

from contextlib import redirect_stdout
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
_ADAPTER = None
_MANIFEST = None


def load_adapter():
    global _ADAPTER, _MANIFEST
    if _ADAPTER is not None:
        return _ADAPTER, 0.0
    start = perf_counter()
    from integration.tembed.serialization import configure_upstream_paths
    source = configure_upstream_paths()
    _MANIFEST = json.loads((ROOT / "manifests/structural-model.json").read_text())
    files = {}
    for item in _MANIFEST["files"]:
        path = ROOT / "artifacts/models/tarte" / item["filename"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise RuntimeError(f"Structural artifact checksum mismatch: {item['filename']}")
        files[(item["repository"], item["filename"])] = path

    import torch
    torch.set_num_threads(int(os.environ.get("TEMBED_TORCH_THREADS", "4")))
    # Load the original required modules without TARTE's umbrella __init__, which
    # also imports unrelated optional predictors. No source implementation is copied.
    package_root = Path(source.root) / "approaches/benchmark_approaches_src/tarte/tarte-ai/tarte_ai"
    package = types.ModuleType("tarte_ai")
    package.__path__ = [str(package_root)]
    package.__file__ = str(package_root / "__init__.py")
    sys.modules["tarte_ai"] = package
    utilities = importlib.import_module("tarte_ai.tarte_utils")

    def pinned_download(repo_id, filename, **kwargs):
        key = (repo_id, filename)
        if key not in files:
            raise RuntimeError(f"Unpinned TARTE artifact requested: {key}")
        return str(files[key])

    utilities.hf_hub_download = pinned_download
    preprocess = importlib.import_module("tarte_ai.tarte_preprocess_table")
    package.TARTE_TableEncoder = preprocess.TARTE_TableEncoder
    package.TARTE_TablePreprocessor = preprocess.TARTE_TablePreprocessor
    # Import the original adapter file directly: the upstream approaches package
    # initializer eagerly imports SentenceTransformers, which TARTE does not use.
    adapter_path = Path(source.root) / "approaches/benchmark_approaches_src/tarte/approach.py"
    adapter_spec = importlib.util.spec_from_file_location("_tembed_tarte_adapter", adapter_path)
    adapter_module = importlib.util.module_from_spec(adapter_spec)
    sys.modules[adapter_spec.name] = adapter_module
    adapter_spec.loader.exec_module(adapter_module)
    TARTEEmbedder = adapter_module.TARTEEmbedder
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"project_root": source.root, "approach": {
        "approach_name": "tarte", "module_path": "approaches/benchmark_approaches_src/tarte",
        "device": "cpu", "layer_index": "all", "n_sample_rows_for_column_embeddings": 50,
    }})
    _ADAPTER = TARTEEmbedder(cfg)
    _ADAPTER.load_trained_model()
    return _ADAPTER, (perf_counter() - start) * 1000


def execute(request):
    import numpy as np
    import pandas as pd
    adapter, load_ms = load_adapter()
    start = perf_counter()
    vectors, inputs = [], []
    for index, rows in enumerate(request["tables"]):
        frame = pd.DataFrame(rows, columns=request["columns"])
        vector = np.asarray(adapter.get_table_embedding(frame), dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0 or not np.isfinite(vector).all():
            raise RuntimeError("TARTE returned a zero or nonfinite vector.")
        vectors.append((vector / norm).tolist())
        inputs.append({"input_index": index, "columns": request["columns"], "rows": rows,
                       "row_count": len(rows), "column_count": len(frame.columns),
                       "column_types": {column: str(dtype) for column, dtype in frame.dtypes.items()},
                       "truncated": False,
                       "preprocessing": "Upstream TARTE table preprocessing fitted independently on each frozen variant; FastText cell/header vectors and numeric normalization; y=None."})
    metadata = {**_MANIFEST, "inputs": inputs, "input_count": len(inputs), "worker_pid": os.getpid(),
                "model_load_ms": round(load_ms, 3), "encode_ms": round((perf_counter() - start) * 1000, 3),
                "cold_start": load_ms > 0, "normalization": "L2 after upstream row mean pooling",
                "token_limit": None, "truncated_input_count": 0}
    return {"embeddings": vectors, "metadata": metadata}


def main():
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                result = execute(json.loads(line))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            result = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(result, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
