"""Persistent TARTE worker in a separately pinned Python environment."""

import atexit
import json
import os
from pathlib import Path
import select
import subprocess
from threading import RLock
from time import perf_counter

import numpy as np
from workers.processes import ensure_running

ROOT = Path(__file__).resolve().parents[1]
_PROCESS = None
_LOG = None
_LOCK = RLock()
_PROCESS_LOCK = RLock()
WORKER_TIMEOUT_SECONDS = 1800
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


def _exchange(process, request, timeout):
    """Bound both pipe writes and a complete response, including partial lines."""
    pending = memoryview(request.encode() + b"\n")
    received = bytearray()
    deadline = perf_counter() + timeout
    while True:
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("Structural worker exceeded its execution deadline; it was stopped. Retry to start a fresh worker.")
        readable, writable, _ = select.select([process.stdout], [process.stdin] if pending else [], [], remaining)
        if writable:
            count = os.write(process.stdin.fileno(), pending[:65536])
            pending = pending[count:]
        if readable:
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Structural worker exited; inspect artifacts/logs/tarte-worker.log.")
            received.extend(chunk)
            if len(received) > MAX_MESSAGE_BYTES:
                raise RuntimeError("Structural worker response exceeds the bounded message size.")
            if b"\n" in received:
                line, extra = received.split(b"\n", 1)
                if extra.strip():
                    raise RuntimeError("Structural worker emitted an invalid multi-message response.")
                return json.loads(line)


def worker_python():
    return Path(os.environ.get("TEMBED_STRUCTURAL_PYTHON", ROOT / ".venv-structural/bin/python"))


def recipe_metadata(recipe_id="tarte"):
    if recipe_id != "tarte":
        raise ValueError("Unknown structural recipe.")
    manifest = ROOT / "manifests/structural-model.json"
    spec = json.loads(manifest.read_text()) if manifest.exists() else {}
    python = worker_python()
    available = bool(spec) and python.exists() and all(
        (ROOT / "artifacts/models/tarte" / x["filename"]).is_file() for x in spec.get("files", [])
    )
    return {**spec, "id": "tarte", "recipe_id": "tarte", "label": "TARTE", "available": available,
            "reason": None if available else "Structural environment or pinned model artifacts are not prepared.",
            "kind": "structural_encoder", "operations": ["compare"], "levels": ["table"],
            "normalization": "L2 after upstream mean-pooled row embeddings",
            "natural_language_query_alignment": False,
            "worker_protocol": "structural-0.1.0"}


def encode_tables(tables: list[list[dict]], columns: list[str], recipe_id="tarte"):
    global _PROCESS, _LOG
    if not tables or len(tables) > 8 or not columns or len(columns) > 128:
        raise ValueError("Expected 1–8 bounded tables with 1–128 columns.")
    if any(not rows or len(rows) > 256 for rows in tables):
        raise ValueError("Each structural table must contain 1–256 frozen rows.")
    metadata = recipe_metadata(recipe_id)
    if not metadata["available"]:
        raise RuntimeError(metadata["reason"])
    request = json.dumps({"tables": tables, "columns": columns}, allow_nan=False)
    if len(request.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError("Structural input exceeds the bounded message size.")
    start = perf_counter()
    with _LOCK:
        with _PROCESS_LOCK:
            ensure_running()
            if _PROCESS is None or _PROCESS.poll() is not None:
                shutdown_structural_worker()
                logs = ROOT / "artifacts/logs"
                logs.mkdir(parents=True, exist_ok=True)
                _LOG = (logs / "tarte-worker.log").open("a")
                env = os.environ.copy()
                env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
                env["MPLCONFIGDIR"] = str(ROOT / "artifacts/cache/matplotlib")
                env["XDG_CACHE_HOME"] = str(ROOT / "artifacts/cache")
                _PROCESS = subprocess.Popen([str(worker_python()), "-m", "workers.structural_runtime"],
                                            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=_LOG, bufsize=0, start_new_session=True)
                os.set_blocking(_PROCESS.stdin.fileno(), False)
                os.set_blocking(_PROCESS.stdout.fileno(), False)
            process = _PROCESS
        try:
            reply = _exchange(process, request, WORKER_TIMEOUT_SECONDS)
        except (OSError, ValueError, RuntimeError, TimeoutError):
            shutdown_structural_worker()
            raise
    if "error" in reply:
        raise RuntimeError(reply["error"])
    vectors = np.asarray(reply["embeddings"], dtype=np.float32)
    if vectors.shape != (len(tables), 768) or not np.isfinite(vectors).all():
        raise RuntimeError("Structural worker returned invalid embeddings.")
    reply["embeddings"] = vectors
    reply["metadata"]["worker_roundtrip_ms"] = round((perf_counter() - start) * 1000, 3)
    return reply


def shutdown_structural_worker():
    global _PROCESS, _LOG
    # Do not wait on the I/O lock: shutdown must interrupt a hung read/write.
    with _PROCESS_LOCK:
        if _PROCESS is not None:
            if _PROCESS.poll() is None:
                _PROCESS.terminate()
                try:
                    _PROCESS.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _PROCESS.kill()
                    _PROCESS.wait(timeout=5)
            for stream in (_PROCESS.stdin, _PROCESS.stdout):
                if stream:
                    stream.close()
            _PROCESS = None
        if _LOG is not None:
            _LOG.close()
            _LOG = None


atexit.register(shutdown_structural_worker)
