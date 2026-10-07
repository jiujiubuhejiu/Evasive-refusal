#!/usr/bin/env python3
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '7' if 'run' in sys.argv[1:] else ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.p1_deadline_factorial import main

if __name__ == '__main__':
    main()
