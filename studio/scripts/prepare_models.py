#!/usr/bin/env python3
"""Materialize exact public model revisions for offline Studio execution."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["minilm", "e5", "granite", "all"], default="minilm")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    specs = json.loads((ROOT / "manifests/models.json").read_text())["models"]
    keys = list(specs) if args.model == "all" else [args.model]
    for key in keys:
        spec = specs[key]
        target = ROOT / "artifacts/models" / key
        required = spec.get("files_sha256", {"model.safetensors": spec["weights_sha256"]})
        if any(not (target / name).is_file() for name in required) and not args.check:
            cached = Path.home() / ".cache/huggingface/hub" / ("models--" + spec["repository"].replace("/", "--")) / "snapshots" / spec["revision"]
            if (cached / "model.safetensors").exists():
                shutil.copytree(cached, target, dirs_exist_ok=True, symlinks=False)
            else:
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=spec["repository"], revision=spec["revision"], local_dir=str(target),
                                  allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*"])
        for name, expected in required.items():
            artifact = target / name
            if not artifact.is_file():
                parser.exit(1, f"Missing {key} artifact: {artifact}\n")
            with artifact.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                parser.exit(1, f"Hash mismatch for {key}/{name}: {digest}\n")
        print(f"Verified {key}: {spec['revision']} / {len(required)} weight, tokenizer, and configuration files")


if __name__ == "__main__":
    main()
