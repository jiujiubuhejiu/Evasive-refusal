#!/usr/bin/env python3
"""Cycle34 repair-target audit entrypoint; never generates model responses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.repair_target_audit import main

if __name__ == '__main__':
    main()
