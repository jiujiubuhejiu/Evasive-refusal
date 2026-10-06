#!/usr/bin/env python3
"""Entrypoint for the approved, isolated P1 v2 pipeline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.prefix_value_v2 import main

if __name__ == "__main__":
    raise SystemExit(main())
