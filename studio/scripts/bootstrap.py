#!/usr/bin/env python3
"""Validate the enclosing TEmBed source without fetching or installing anything."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.tembed.source import SourceError, resolve_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only validation (also the default).")
    parser.add_argument("--development", action="store_true", help="Allow explicitly modified or alternate benchmark source.")
    args = parser.parse_args()
    try:
        record = resolve_source(development=args.development or os.environ.get("TEMBED_DEVELOPMENT") == "1")
    except (SourceError, OSError, ValueError) as exc:
        parser.exit(1, f"Setup check failed: {exc}\n")
    print(json.dumps(asdict(record), indent=2))
    print("TEmBed source verified. Model environments and scenario data are separate setup steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
