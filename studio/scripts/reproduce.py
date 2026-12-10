#!/usr/bin/env python3
"""Inspect or reproduce a portable experiment without its original run database."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, help="A new, empty output directory; never the original run directory.")
    parser.add_argument("--inspect", action="store_true", help="Verify prerequisites without executing.")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.artifact_root is None:
            parser.error("The isolated worker needs --artifact-root.")
        root = args.artifact_root.resolve()
        os.environ.update(TEMBED_ARTIFACT_ROOT=str(root), TEMBED_REGISTRY_PATH=str(root / "registry.json"))
    from api.portability import MAX_BUNDLE_BYTES, inspect_bundle, reproduce_bundle, _reproduce_here
    if args.bundle.stat().st_size > MAX_BUNDLE_BYTES:
        parser.error("Portable bundles are limited to 32 MiB.")
    bundle = json.loads(args.bundle.read_text())
    if args.inspect:
        result = inspect_bundle(bundle)
        print(json.dumps(result, indent=2))
        return 0 if result["can_reproduce"] else 1
    if args.artifact_root is None:
        parser.error("Choose a new --artifact-root for recomputation.")
    if args.worker:
        def terminate(_signum, _frame):
            from workers.processes import stop_all_workers
            stop_all_workers()
            raise KeyboardInterrupt("Reproduction was stopped.")
        signal.signal(signal.SIGTERM, terminate)
        try:
            result = _reproduce_here(bundle, args.artifact_root.resolve())
        except (Exception, KeyboardInterrupt) as exc:
            result = {"error": str(exc)[:4000]}
        (args.artifact_root / "reproduction.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 2 if "error" in result else 0 if result["matched"] else 1
    result = reproduce_bundle(bundle, artifact_root=args.artifact_root, timeout_seconds=args.timeout_seconds)
    print(json.dumps({"matched": result["matched"], "bundle_id": result["bundle_id"],
                      "new_run_id": result["run"]["id"], "result": str(args.artifact_root / "reproduction.json")}, indent=2))
    return 0 if result["matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
