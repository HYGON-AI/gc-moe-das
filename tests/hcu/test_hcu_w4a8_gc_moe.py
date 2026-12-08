"""Test HCU W4A8 (MXFP4 weights, FP8-style activation) routed expert accuracy."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.hcu.hcu_gc_moe_cases import main


if __name__ == '__main__':
    main(routed_precision='fp8_fp4')