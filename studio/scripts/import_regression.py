#!/usr/bin/env python3
"""Validate or import a local supervised numeric CSV specification."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_data.regression import preview_regression, import_regression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path, help="JSON RegressionImportSpec containing the UTF-8 CSV and mappings.")
    parser.add_argument("--import", dest="publish", action="store_true", help="Publish the validated local package; does not fit models.")
    args = parser.parse_args()
    if args.specification.stat().st_size > 6_000_000:
        parser.error("Specification exceeds the supported size.")
    spec = json.loads(args.specification.read_text())
    preview = preview_regression(spec)
    if args.publish and preview["valid"]:
        print(json.dumps(import_regression(spec, preview["fingerprint"]), indent=2))
    else:
        print(json.dumps(preview, indent=2))
    return 0 if preview["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
