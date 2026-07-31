#!/usr/bin/env python3
"""Cycle 7 entrypoint for the frozen paired causal analysis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_selective_cycle6_causal import main


if __name__ == "__main__":
    raise SystemExit(main())
