#!/usr/bin/env python3
"""Isolated Qwen environment only; no modification of shared Llama workers."""
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
if "run" not in sys.argv[1:]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.qwen_prefix_p1 import main

if __name__ == "__main__":
    raise SystemExit(main())
