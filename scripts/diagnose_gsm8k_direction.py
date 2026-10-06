#!/usr/bin/env python3
"""CPU-only entry point; environment caps precede numerical-library imports."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.gsm8k_diagnosis import main

if __name__ == "__main__":
    raise SystemExit(main())
