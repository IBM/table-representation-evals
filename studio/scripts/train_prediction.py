#!/usr/bin/env python3
"""Fit fixed prediction recipes and evaluate the same held-out data slice."""

from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from studio_data.train_prediction import main

if __name__ == "__main__":
    main()
