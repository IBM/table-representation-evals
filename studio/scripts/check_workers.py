#!/usr/bin/env python3
"""Exercise actual isolated model workers; writes an explicit smoke-test record."""

import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import pandas as pd
    from workers.encoders import encode_texts, shutdown_workers
    from workers.native_predictor import NativePredictor, shutdown_native_worker
    from integration.tembed.serialization import serialize_rows

    evidence = {"purpose": "Synthetic input smoke test of real workers; not scenario performance", "encoders": []}
    texts = serialize_rows([{"item": "music player", "capacity": "32 GB"}, {"item": "music player", "capacity": "64 GB"}])
    for key in ("minilm", "e5", "granite"):
        first = encode_texts(texts, key)
        repeated = encode_texts(texts, key)
        assert np.allclose(first["embeddings"], repeated["embeddings"], atol=1e-6)
        assert np.allclose(np.linalg.norm(first["embeddings"], axis=1), 1, atol=1e-5)
        assert first["metadata"]["worker_pid"] == repeated["metadata"]["worker_pid"]
        evidence["encoders"].append({"recipe": key, "shape": list(first["embeddings"].shape),
                                      "metadata": first["metadata"], "repeat_encode_ms": repeated["metadata"]["encode_ms"]})
    frame = pd.DataFrame({"size": np.linspace(.2, 3, 64), "quality": ["good", "excellent"] * 32})
    target = np.linspace(100, 1500, 64)
    start = perf_counter()
    native = NativePredictor().fit(frame, target)
    predictions = native.predict(frame.iloc[[3, 12, 30]].copy())
    assert predictions.shape == (3,) and np.isfinite(predictions).all()
    evidence["native"] = {"metadata": native.metadata, "predictions": predictions.tolist(),
                          "wall_seconds": perf_counter() - start}
    out = ROOT / "artifacts/evidence/worker-smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2))
    shutdown_workers()
    shutdown_native_worker()
    print("Passed isolated MiniLM/E5/Granite repeatability and native TabDPT finite-output smoke checks.")
    print(out)


if __name__ == "__main__":
    main()
