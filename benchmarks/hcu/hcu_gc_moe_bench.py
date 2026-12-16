"""Benchmark HCU gfx938 W4A8 GC MoE decode latency."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from gc_moe import (get_symm_buffer_for_gc_moe_hcu, hcu_eplb_plan, hcu_eplb_shard,
                    hcu_fp4_fp4_gc_moe, hcu_fp8_fp4_gc_moe)
from gc_moe.layout.hcu_gc_moe import (code4_enabled, mxfp4_enabled,
                                    mxfp4_to_u4_pair,
                                    pack_hcu_code4_weights,
                                    pack_hcu_weights_from_mxfp4,
                                    pack_hcu_weights_from_u4)
from tests.hcu.hcu_gc_moe_cases import (
    MODEL_PRESETS,
    _grouped_pack,
    init_dist,
    workload,
)


ROUTED_OPERATORS = {'fp4_fp4': hcu_fp4_fp4_gc_moe, 'fp8_fp4': hcu_fp8_fp4_gc_moe}


def main(*, routed_precision, shared=False):
    parser = argparse.ArgumentParser(description='Benchmark HCU GC MoE decode.')
    parser.add_argument('--model', choices=MODEL_PRESETS, default='dsv4.1-flash')
    parser.add_argument('--experts', type=int, default=None,
                        help='override the preset expert count (use 8 for a quick run)')
    parser.add_argument('--capacity', type=int, default=64)
    parser.add_argument('--tokens', type=int, nargs='+', default=(1, 8, 32, 64))
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--clamp', type=float, default=10.0)
    parser.add_argument('--routing', choices=('local', 'global', 'skew'),
                        default='local',
                        help='local keeps every route on this rank (reference '
                             'exact); global spreads them like production EP; '
                             'skew sends 80%% of routes to four hot experts')
    parser.add_argument('--eplb-extra', type=int, default=0,
                        help='enable fused EPLB with this many extra physical slots '
                             '(multiple of 8, 8 ranks, native backend)')
    parser.add_argument('--routed-fp8-group', type=int, default=None,
                        help='requantize routed experts to FP8 with this K group '
                             '(native backend only)')
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    if min(args.tokens) < 0 or max(args.tokens) > args.capacity:
        parser.error('token counts must fit the capacity')

    group = init_dist()
    rank, ranks = group.rank(), group.size()
    hidden, intermediate, num_experts, topk = MODEL_PRESETS[args.model]
    if args.experts is not None:
        num_experts = args.experts
    if num_experts % ranks:
        raise ValueError('experts must be divisible by the EP size')
    geometry = (hidden, intermediate, num_experts, topk)
    x, ids, weights, routed, shared_weights, shared_x = workload(
        rank, ranks, args.capacity, geometry, shared=shared,
        routing=args.routing)
    grouped = args.routed_fp8_group
    eplb_extra = args.eplb_extra
    eplb_meta = None
    if eplb_extra:
        if ranks != 8:
            raise ValueError('fused EPLB supports 8 ranks only')
        if grouped:
            raise ValueError('fused EPLB does not support grouped FP8 weights')
        if eplb_extra % 8 or num_experts % 8:
            raise ValueError('EPLB needs logical experts and replicas in multiples of 8')
        num_physical = num_experts + eplb_extra
        # Plan from the observed logical route counts, as a rebalance would.
        plan_tokens = min(args.capacity, max(args.tokens))
        counts = torch.bincount(ids[:plan_tokens].reshape(-1).cpu(),
                                minlength=num_experts).to(torch.float64)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
        phy2log, eplb_meta = hcu_eplb_plan(counts.numpy(), num_experts,
                                           num_physical, ranks)
        sharded = hcu_eplb_shard(group, (*routed[0], *routed[1]), phy2log,
                                 num_experts)
        routed_packed = ((sharded[0], sharded[1]), (sharded[2], sharded[3]))
    else:
        num_physical = num_experts
        routed_packed = routed
    if grouped:
        if grouped != 128:
            raise ValueError('grouped FP8 routed weights support K128 only')
        if os.environ.get('GC_MOE_HCU_BACKEND', 'deepgemm') != 'native':
            raise ValueError('grouped FP8 routed weights need the native backend')
        packed = _grouped_pack(routed, grouped)
    else:
        # The u4 pair is also what the accuracy reference consumes.
        codes1, scales1 = mxfp4_to_u4_pair(routed[0])
        codes2, scales2 = mxfp4_to_u4_pair(routed[1])
        if routed_packed is routed:
            pack_codes1, pack_scales1 = codes1, scales1
            pack_codes2, pack_scales2 = codes2, scales2
        else:
            pack_codes1, pack_scales1 = mxfp4_to_u4_pair(routed_packed[0])
            pack_codes2, pack_scales2 = mxfp4_to_u4_pair(routed_packed[1])
        if code4_enabled():
            packed = pack_hcu_code4_weights(routed_packed[0], routed_packed[1])
        elif mxfp4_enabled():
            packed = pack_hcu_weights_from_mxfp4(routed_packed[0], routed_packed[1])
        else:
            packed = pack_hcu_weights_from_u4((pack_codes1, pack_scales1),
                                              (pack_codes2, pack_scales2),
                                              capacity=args.capacity)
    workspace = get_symm_buffer_for_gc_moe_hcu(
        group, num_physical, args.capacity, topk, hidden, intermediate,
        num_shared_experts=int(shared), shared_fp8_fp8_ptpc=shared,
        routed_precision=routed_precision,
        eplb_meta=eplb_meta,
        num_logical_experts=(num_experts if eplb_meta is not None else None))
    decode = ROUTED_OPERATORS[routed_precision]
    results = []
    try:
        for tokens in args.tokens:
            tokens = min(tokens, args.capacity)
            workspace.x[:tokens].copy_(x[:tokens])
            workspace.topk_idx[:tokens].copy_(ids[:tokens])
            workspace.topk_weights[:tokens].copy_(weights[:tokens])
            if shared:
                workspace.shared_x[:tokens].copy_(shared_x[:tokens])
            out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device='cuda')

            def step():
                shared_kwargs = {}
                if shared:
                    shared_kwargs = dict(shared_l1_weights=shared_weights[0],
                                         shared_l2_weights=shared_weights[1])
                step_kwargs = dict(activation_clamp=args.clamp,
                                   num_tokens_bound=args.capacity,
                                   **shared_kwargs)
                if grouped:
                    step_kwargs['recipe'] = (1, 1, grouped)
                decode(out, *packed, workspace, None, **step_kwargs)

            for _ in range(args.warmup):
                step()
            torch.cuda.synchronize()
            dist.barrier(group)
            rows_min = rows_max = None
            if getattr(workspace, '_native_route_counts', None) is not None:
                rows = workspace._native_route_counts.sum().to(torch.float64).cpu()
                lo = torch.tensor([rows.item()], dtype=torch.float64)
                hi = torch.tensor([rows.item()], dtype=torch.float64)
                dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
                dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
                rows_min = float(lo.item())
                rows_max = float(hi.item())
            if os.environ.get('GC_MOE_BENCH_SUBMIT') == '1':
                # Pure host submission of the same step (nothing synchronised),
                # then the same steps including the GPU.  If they match, the
                # step is launch-bound rather than GPU-bound.
                t0 = time.perf_counter()
                for _ in range(args.iters):
                    step()
                submit = (time.perf_counter() - t0) / args.iters * 1e6
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t0) / args.iters * 1e6
                slow = torch.tensor([submit, wall], dtype=torch.float64,
                                    device='cpu')
                dist.all_reduce(slow, op=dist.ReduceOp.MAX, group=group)
                if rank == 0:
                    print(f'  submit={slow[0].item():.1f} '
                          f'wall={slow[1].item():.1f} us  '
                          f'({100 * slow[0].item() / slow[1].item():.0f}% host)',
                          flush=True)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                step()
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end) / args.iters
            slowest = torch.tensor([elapsed], dtype=torch.float64, device='cpu')
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
            results.append(dict(tokens=tokens,
                                latency_us=float(slowest.item() * 1000.0),
                                rows_min=rows_min, rows_max=rows_max))
            if rank == 0:
                print(json.dumps(results[-1]), flush=True)
        if args.output_json and rank == 0:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(dict(
                model=args.model, shared_expert=shared, ranks=ranks,
                routed_precision=routed_precision, results=results), indent=2) + '\n')
    finally:
        workspace.destroy()
        dist.destroy_process_group()