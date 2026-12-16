"""Test fused-EPLB (GC-ECO) HCU W4A8 routed experts on eight ranks.

Two EP8 scenarios, each with +8 physical slots (one replica slot per rank, at
most two copies per logical expert), run with the native 4-bit fused path
(MXFP4 unless GC_MOE_HCU_CODE4=1 selects per-channel code4):
  * 192 experts (24 per rank), 64 tokens per rank;
  * 48 experts (6 per rank), 128 tokens per rank.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import os
import sys

import torch.distributed as dist

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.hcu.hcu_gc_moe_cases import check, init_dist  # noqa: E402

EPLB_EXTRA = 8
SCENARIOS = (
    dict(name='192e_64t', model='dsv4.1-flash-192', experts=None,
         capacity=64, tokens=64, logical_experts=192, per_rank=24),
    dict(name='48e_128t', model='dsv4.1-flash-192', experts=48,
         capacity=128, tokens=128, logical_experts=48, per_rank=6),
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--clamp', type=float, default=10.0)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    if os.environ.get('GC_MOE_HCU_BACKEND', 'deepgemm') != 'native':
        raise SystemExit('fused EPLB needs the native backend: use --native')
    if (os.environ.get('GC_MOE_HCU_CODE4') != '1'
            and os.environ.get('GC_MOE_HCU_MXFP4') != '1'):
        # The 48-expert case has six logical experts per rank, so the fused
        # 4-bit path is required; MXFP4 is the default checkpoint format.
        os.environ['GC_MOE_HCU_MXFP4'] = '1'
    packing = 'code4' if os.environ.get('GC_MOE_HCU_CODE4') == '1' else 'mxfp4'
    group = init_dist()
    try:
        failed = False
        for scenario in SCENARIOS:
            if group.rank() == 0:
                print(f"=== {scenario['name']}: experts={scenario['logical_experts']} "
                      f"({scenario['per_rank']}/rank) "
                      f"physical={scenario['logical_experts'] + EPLB_EXTRA} "
                      f"tokens={scenario['tokens']}/rank packing={packing}",
                      flush=True)
            case = Namespace(
                model=scenario['model'], experts=scenario['experts'],
                routed_fp8_group=None, eplb_extra=EPLB_EXTRA,
                capacity=scenario['capacity'], tokens=[scenario['tokens']],
                clamp=args.clamp, debug=args.debug)
            results = check(case, group, routed_precision='fp8_fp4', shared=False)
            failed |= not all(row['passed'] for row in results)
        if failed:
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
