#!/usr/bin/env python3
"""Cycle 7 entrypoint for complete blind endpoint-transition adjudication."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adjudicate_selective_cycle6_transitions import main


if __name__ == "__main__":
    raise SystemExit(main())
