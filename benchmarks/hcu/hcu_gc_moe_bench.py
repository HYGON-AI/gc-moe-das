"""Benchmark HCU gfx938 W4A8 GC MoE decode latency."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from gc_moe import get_symm_buffer_for_gc_moe_hcu, hcu_fp4_fp4_gc_moe, hcu_fp8_fp4_gc_moe
from gc_moe.impls.hcu.backend import selected_backend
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
    parser.add_argument('--routing', choices=('local', 'global'),
                        default='local',
                        help='local keeps every route on this rank (reference '
                             'exact); global spreads them like production EP')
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
    native = selected_backend() == 'native'
    grouped = args.routed_fp8_group
    if grouped:
        if grouped != 128:
            raise ValueError('grouped FP8 routed weights support K128 only')
        if not native:
            raise ValueError('grouped FP8 routed weights need the native backend')
        packed = _grouped_pack(routed, grouped)
    elif native and code4_enabled():
        packed = pack_hcu_code4_weights(routed[0], routed[1])
    elif native and mxfp4_enabled():
        # Native default: keep the checkpoint's MXFP4 K32 block scales.
        packed = pack_hcu_weights_from_mxfp4(routed[0], routed[1])
    else:
        codes1, scales1 = mxfp4_to_u4_pair(routed[0])
        codes2, scales2 = mxfp4_to_u4_pair(routed[1])
        packed = pack_hcu_weights_from_u4((codes1, scales1),
                                          (codes2, scales2),
                                          capacity=args.capacity)
    workspace = get_symm_buffer_for_gc_moe_hcu(
        group, num_experts, args.capacity, topk, hidden, intermediate,
        num_shared_experts=int(shared), shared_fp8_fp8_ptpc=shared,
        routed_precision=routed_precision)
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
            results.append(dict(tokens=tokens, latency_us=float(slowest.item() * 1000.0)))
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