#!/usr/bin/env python3
"""Only explicit workers expose their leased GPU; all processes cap CPU threads."""
import os
from pathlib import Path
import sys
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if len(sys.argv) < 2 or sys.argv[1] != "worker":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lazymode.gsm8k_qualified_causal import main
if __name__ == "__main__":
    main()
