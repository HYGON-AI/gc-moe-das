"""Benchmark HCU W4A8 routed decode with a BF16 shared expert."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.hcu.hcu_gc_moe_bench import main


if __name__ == '__main__':
    main(routed_precision='fp8_fp4', shared=True)