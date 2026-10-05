#!/usr/bin/env python3
"""Run the frozen Cycle 20 protocol; use --help for independently resumable stages."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.evidence_steering.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
