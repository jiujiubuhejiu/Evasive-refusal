#!/usr/bin/env python3
"""Thread-capped entry; only child workers expose their assigned GPU."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
if len(sys.argv) < 2 or sys.argv[1] != "worker":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.gsm8k_tail_replay import main

if __name__ == "__main__":
    main()
