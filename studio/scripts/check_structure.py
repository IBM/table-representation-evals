#!/usr/bin/env python3
"""Measure a real structural encoder on explicit synthetic control variants."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    from workers.structural import encode_tables, shutdown_structural_worker
    original = [
        {"Customer": "Asha", "Item": "lamp", "Quantity": 1},
        {"Customer": "Ben", "Item": "chair", "Quantity": 2},
        {"Customer": "Asha", "Item": "chair", "Quantity": 1},
        {"Customer": "Cora", "Item": "lamp", "Quantity": 3},
    ]
    reordered = [original[i] for i in [3, 1, 0, 2]]
    shuffled = [dict(row, Item=item) for row, item in zip(original, ["chair", "lamp", "lamp", "chair"])]
    result = encode_tables([original, reordered, shuffled], ["Customer", "Item", "Quantity"])
    vectors = result["embeddings"]
    assert vectors.shape == (3, 768) and np.isfinite(vectors).all()
    reorder_cos = float(vectors[0] @ vectors[1])
    shuffle_cos = float(vectors[0] @ vectors[2])
    assert reorder_cos > .999, "TARTE failed the benign row-order control."
    evidence = {"purpose": "Synthetic control smoke test of real TARTE; not a benchmark aggregate",
                "metadata": result["metadata"], "similarities": {"reordered": reorder_cos, "shuffled": shuffle_cos},
                "triplet_margin": reorder_cos - shuffle_cos}
    path = ROOT / "artifacts/evidence/structural-smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2))
    shutdown_structural_worker()
    print(json.dumps({"shape": list(vectors.shape), "reordered": reorder_cos, "shuffled": shuffle_cos,
                      "margin": reorder_cos - shuffle_cos, "encode_ms": result["metadata"]["encode_ms"]}))


if __name__ == "__main__":
    main()
