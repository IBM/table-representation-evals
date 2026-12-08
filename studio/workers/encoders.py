"""Pinned text encoders behind a persistent, separately spawned model process.

The parent process does not import Torch. Actual table/row serialization lives in
integration.tembed.serialization and calls the verified benchmark implementation.
"""

from __future__ import annotations

import atexit
from workers.processes import ModelPool
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_POOL: ModelPool | None = None
_POOL_LOCK = RLock()
_MODELS: dict[str, Any] = {}
_WEIGHT_CHECKS: set[tuple[str, int, int, str]] = set()
_FILE_CHECKS: set[tuple[str, int, int, str]] = set()


def _registry() -> dict:
    return json.loads((ROOT / "manifests/models.json").read_text())["models"]


def _model_path(recipe_id: str) -> Path:
    spec = _registry()[recipe_id]
    local = ROOT / "artifacts" / "models" / recipe_id
    if (local / "model.safetensors").is_file():
        return local
    cache = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
    cached = cache / ("models--" + spec["repository"].replace("/", "--")) / "snapshots" / spec["revision"]
    if (cached / "model.safetensors").is_file():
        return cached
    raise FileNotFoundError(f"Pinned {recipe_id} checkpoint is missing. Run scripts/prepare_models.py --model {recipe_id}.")


def implementation_hash() -> str:
    """Bind persisted vectors and fitted predictors to their encoding code."""
    digest = hashlib.sha256()
    for name in ("encoders.py", "processes.py"):
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256((ROOT / "workers" / name).read_bytes()).digest())
    return digest.hexdigest()


def recipe_metadata(recipe_id: str) -> dict:
    specs = _registry()
    if recipe_id not in specs:
        raise ValueError(f"Unknown encoder recipe: {recipe_id}")
    spec = dict(specs[recipe_id])
    try:
        path = _model_path(recipe_id)
        _validate_artifacts(path, spec)
        available = True
        reason = None
    except (FileNotFoundError, RuntimeError) as exc:
        path, available = None, False
        reason = str(exc)
    return {
        **spec, "id": recipe_id, "recipe_id": recipe_id, "available": available,
        "reason": reason,
        "kind": "neural_text_encoder", "normalization": "L2",
        "device": os.environ.get("TEMBED_DEVICE", "cpu"),
        "worker_protocol": "0.1.0", "runtime": "persistent isolated Python process",
        "implementation_hash": implementation_hash(),
        "checkpoint_path": str(path) if path else None,
        "serialization_provider": "shared TEmBed sentence_transformer approach_utils",
        "sentence_transformers_version": version("sentence-transformers"),
        "transformers_version": version("transformers"),
        "torch_version": version("torch"),
    }


def available_recipes() -> list[dict]:
    return [recipe_metadata(key) for key in _registry()]


def _validate_weights(path: Path, expected: str | None) -> str:
    weight = path / "model.safetensors"
    stat = weight.stat()
    if not expected:
        raise RuntimeError("Model weights must have a pinned SHA-256 before execution.")
    identity = (str(weight.resolve()), stat.st_size, stat.st_mtime_ns, expected)
    if identity not in _WEIGHT_CHECKS:
        with weight.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Checkpoint hash does not match pinned model: {path.name}")
        _WEIGHT_CHECKS.add(identity)
    return expected


def _validate_artifacts(path: Path, spec: dict) -> None:
    _validate_weights(path, spec["weights_sha256"])
    for filename, expected in spec.get("files_sha256", {}).items():
        if filename == "model.safetensors":
            continue
        file = path / filename
        stat = file.stat()
        identity = (str(file.resolve()), stat.st_size, stat.st_mtime_ns, expected)
        if identity not in _FILE_CHECKS:
            with file.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise RuntimeError(f"Pinned model configuration/tokenizer mismatch: {filename}")
            _FILE_CHECKS.add(identity)


def _encode_in_worker(texts: list[str], recipe_id: str, role: str) -> dict:
    # Only executed in the child process unless explicit in-process development
    # mode is requested. This keeps neural dependencies out of API imports.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(int(os.environ.get("TEMBED_TORCH_THREADS", "4")))
    spec = _registry()[recipe_id]
    path = _model_path(recipe_id)
    _validate_artifacts(path, spec)
    weight_hash = _validate_weights(path, spec["weights_sha256"])
    load_ms = 0.0
    cold = recipe_id not in _MODELS
    if cold:
        start = perf_counter()
        model = SentenceTransformer(str(path), device=os.environ.get("TEMBED_DEVICE", "cpu"), local_files_only=True)
        model.max_seq_length = spec["max_seq_length"]
        model.eval()
        _MODELS[recipe_id] = model
        load_ms = (perf_counter() - start) * 1000
    model = _MODELS[recipe_id]
    prefix = spec["input_prefix"][role]
    model_inputs = [prefix + text for text in texts]
    start = perf_counter()
    # Capture the exact tokenized/truncated inputs consumed by the model.
    tokenized = model.tokenizer(model_inputs, add_special_tokens=True, truncation=False, verbose=False)
    full_counts = [len(ids) for ids in tokenized["input_ids"]]
    visible = model.tokenizer(model_inputs, add_special_tokens=True, truncation=True,
                              max_length=model.max_seq_length)
    inputs = [{
        "input_index": i, "serialized_text": texts[i], "model_input": model_inputs[i],
        "token_count_before_truncation": full_counts[i],
        "token_count_used": len(ids), "truncated": full_counts[i] > len(ids),
        "model_visible_tokens": model.tokenizer.convert_ids_to_tokens(ids),
        "model_visible_text": model.tokenizer.decode(ids),
    } for i, ids in enumerate(visible["input_ids"])]
    tokenize_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    with torch.inference_mode():
        embeddings = model.encode(model_inputs, batch_size=spec.get("batch_size", 32), show_progress_bar=False,
                                  normalize_embeddings=True, convert_to_numpy=True)
    encode_ms = (perf_counter() - start) * 1000
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(texts), spec["dimension"]) or not np.isfinite(embeddings).all():
        raise RuntimeError("Encoder returned invalid shape or nonfinite values.")
    metadata = recipe_metadata(recipe_id)
    metadata.update({
        "role": role, "weights_sha256": weight_hash, "cold_start": cold,
        "model_load_ms": round(load_ms, 3), "tokenize_ms": round(tokenize_ms, 3),
        "encode_ms": round(encode_ms, 3), "input_count": len(texts),
        "truncated_input_count": sum(x["truncated"] for x in inputs),
        "inputs": inputs, "worker_pid": os.getpid(),
    })
    return {"embeddings": embeddings, "metadata": metadata}


def encode_texts(texts: list[str], recipe_id: str = "minilm", *, role: str = "document") -> dict:
    if recipe_id not in _registry():
        raise ValueError(f"Unknown encoder recipe: {recipe_id}")
    if role not in {"query", "document"}:
        raise ValueError("Encoder role must be query or document.")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("Expected a nonempty list of strings.")
    if len(texts) > 100000 or any(len(t) > 1000000 for t in texts):
        raise ValueError("Encoder batch exceeds bounded input limits.")
    start = perf_counter()
    if os.environ.get("TEMBED_ENCODER_IN_PROCESS") == "1":
        with _POOL_LOCK:
            result = _encode_in_worker(texts, recipe_id, role)
    else:
        global _POOL
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ModelPool()
            pool = _POOL
        result = pool.call(_encode_in_worker, texts, recipe_id, role)
    result["metadata"]["worker_roundtrip_ms"] = round((perf_counter() - start) * 1000, 3)
    return result


def shutdown_workers() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


atexit.register(shutdown_workers)
