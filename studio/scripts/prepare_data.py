#!/usr/bin/env python3
"""Acquire pinned scenario data and prepare label-independent serving artifacts."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio_data.prepare import prepare_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify and reuse downloaded artifacts; never contact a source.")
    parser.add_argument("--dataset", action="append", help="Prepare only this registered dataset; repeat to select several.")
    args = parser.parse_args()
    prepare_all(offline=args.offline, dataset_ids=args.dataset)


if __name__ == "__main__":
    main()
