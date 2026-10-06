#!/usr/bin/env python3
"""CPU-only saved-output parser audit; no model framework is imported."""
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.gsm8k_answer_audit import main

if __name__ == "__main__":
    main()
