#!/usr/bin/env python3
"""Acquire pinned native prediction and optional structural model artifacts."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workers.artifacts import download_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tabdpt", "tarte", "all"], default="tabdpt")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.model in {"tabdpt", "all"}:
        spec = json.loads((ROOT / "manifests/native-predictor.json").read_text())
        url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['filename']}"
        path = download_verified(url, ROOT / "artifacts/models/tabdpt" / spec["filename"], spec["weights_sha256"], offline=args.offline)
        print(f"Verified TabDPT: {path.name}", flush=True)
    if args.model in {"tarte", "all"}:
        spec = json.loads((ROOT / "manifests/structural-model.json").read_text())
        for entry in spec["files"]:
            url = f"https://huggingface.co/{entry['repository']}/resolve/{entry['revision']}/{entry['filename']}"
            print(f"Verifying/acquiring {entry['filename']} ({entry['size_bytes']:,} bytes)", flush=True)
            download_verified(url, ROOT / "artifacts/models/tarte" / entry["filename"], entry["sha256"], offline=args.offline)
        print("Verified TARTE artifacts.")


if __name__ == "__main__":
    main()
