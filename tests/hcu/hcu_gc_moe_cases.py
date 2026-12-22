"""Shared HCU W4A8 GC MoE inputs, references, and accuracy checks."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.distributed as dist

from gc_moe import (
    get_symm_buffer_for_gc_moe_hcu,
    hcu_eplb_plan,
    hcu_eplb_shard,
    hcu_fp4_fp4_gc_moe,
    hcu_fp8_fp4_gc_moe,
    transform_weights_for_gc_moe_hcu,
)
from gc_moe.impls.hcu.backend import selected_backend
from gc_moe.layout.hcu_gc_moe import (
    mxfp4_to_u4_pair,
    dequantize_mxfp4,
    code4_enabled,
    code4_quantize,
    mxfp4_enabled,
    pack_hcu_code4_weights,
    pack_hcu_weights_from_mxfp4,
    pack_hcu_weights_from_u4,
    quantize_fp8_grouped,
    sign_extend_u4,
    tile_fp8_weights,
    untilt_fp8_weight,
)

DEFAULT_TOKENS = (0, 1, 2, 4, 8, 16, 32, 64)
MODEL_PRESETS = {
    'dsv4.1-flash': (5120, 2304, 384, 6),
    'dsv4.1-flash-192': (5120, 2304, 192, 6),
    'dsv4.1-flash-dspark': (5120, 2304, 128, 3),
}
ROUTED_OPERATORS = {
    'fp4_fp4': hcu_fp4_fp4_gc_moe,
    'fp8_fp4': hcu_fp8_fp4_gc_moe,
}
ROUTED_PRECISION_LABELS = {'fp4_fp4': 'w4a4', 'fp8_fp4': 'w4a8'}
_BOUNDARIES = None


def _ue8m0_scale(amax: torch.Tensor, headroom: float, min_exp: int) -> Tuple[torch.Tensor, torch.Tensor]:
    log2 = torch.ceil(torch.log2(amax.clamp_min(2 ** -40)) - headroom)
    exponent = (log2 + 127).clamp(min_exp, 254)
    return torch.exp2(exponent - 127.0), exponent.to(torch.uint8)


def quant_mxfp4(x: torch.Tensor, group: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per (row, K32) MXFP4: e2m1 codes with UE8M0 scales."""
    shape, k = x.shape[:-1], x.shape[-1]
    dev = x.device
    global _BOUNDARIES
    if _BOUNDARIES is None or _BOUNDARIES.device != dev:
        _BOUNDARIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev)
    w = x.float().reshape(*shape, k // group, group)
    amax = w.abs().amax(-1)
    scale, code = _ue8m0_scale(amax, 2.0, 113)
    q = w / scale.unsqueeze(-1)
    codes = torch.bucketize(q.abs(), _BOUNDARIES)
    sign = (q < 0).to(torch.uint8)
    nibbles = (sign << 3) | codes.to(torch.uint8)
    packed = (nibbles[..., 1::2] << 4 | nibbles[..., 0::2]).reshape(*shape, k // 2)
    return packed.contiguous(), code.reshape(*shape, k // group).contiguous()


def quantize_fp8_per_channel(x):
    values = x.float()
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0
    return (values * scale.reciprocal()).clamp(-448., 448.).to(torch.float8_e4m3fn), scale


def quantize_int8_activation(x):
    values = x.float()
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 127.0
    q = torch.round(values / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def init_dist():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo', timeout=timedelta(minutes=15))
    return dist.group.WORLD


def workload(rank, ranks, capacity, geometry, *, shared, routing='local'):
    torch.manual_seed(20261208 + rank)
    hidden, intermediate, num_experts, topk = geometry
    local_experts = num_experts // ranks
    x = (torch.randn(capacity, hidden, device='cuda') * .1).bfloat16()
    generator = torch.Generator().manual_seed(777 + 131 * rank)
    if routing == 'local':
        # Local routing keeps the reference exact without a second all-to-all.
        ids = (rank * local_experts + torch.randint(
            0, local_experts, (capacity, topk), generator=generator)).cuda()
    elif routing == 'global':
        # Production EP: this rank only owns the routes that land on it, i.e.
        # tokens*topk/ranks rows.  Timing use only - the reference would need
        # the full all-to-all.
        ids = (torch.randint(0, num_experts, (capacity, topk),
                             generator=generator)).cuda()
    elif routing == 'skew':
        # Skewed EP trace: 80% of routes hit the first four logical experts
        # (all on rank 0's home slice without replicas), the rest spread
        # uniformly.  Timing only, like 'global'.
        hot = min(4, num_experts)
        choice = torch.rand((capacity, topk), generator=generator)
        hot_ids = torch.randint(0, hot, (capacity, topk), generator=generator)
        cold_ids = torch.randint(0, num_experts, (capacity, topk),
                                 generator=generator)
        ids = torch.where(choice < 0.8, hot_ids, cold_ids).cuda()
    else:
        raise ValueError(f"routing must be 'local', 'global' or 'skew', got {routing!r}")
    weights = torch.rand(capacity, topk, generator=generator).cuda()
    weights /= weights.sum(-1, keepdim=True)

    def routed_weight(n, k):
        weight = torch.empty((local_experts, n, k // 2), dtype=torch.uint8, device='cuda')
        scales = torch.empty((local_experts, n, k // 32), dtype=torch.uint8, device='cuda')
        for e in range(local_experts):
            src = (torch.randn((1, n, k), device='cuda') * .02).bfloat16()
            wp, sf = quant_mxfp4(src)
            weight[e:e + 1].copy_(wp)
            scales[e:e + 1].copy_(sf)
        return weight, scales

    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    routed = tuple(routed_weight(n, k) for n, k in shapes)
    shared_weights = None
    shared_x = None
    if shared:
        shared_weights = tuple(quantize_fp8_per_channel(
            (torch.randn((n, k), device='cuda') * .02).bfloat16()) for n, k in shapes)
        shared_x = (torch.randn(capacity, hidden, device='cuda') * .1).bfloat16()
    return x, ids, weights, routed, shared_weights, shared_x


def _grouped_pack(routed, group):
    """Requantize the routed MXFP4 source to grouped FP8 with FP32 scales."""
    packed = []
    for pair in routed:
        codes, scales = mxfp4_to_u4_pair(pair)
        experts, rows, k = codes.shape
        quantized = torch.empty((experts, rows, k),
                                dtype=torch.float8_e4m3fn, device=codes.device)
        grouped_scales = torch.empty((experts, k // group, rows),
                                     dtype=torch.float32, device=codes.device)
        for expert in range(experts):
            source = (sign_extend_u4(codes[expert]).float()
                      * scales[expert].unsqueeze(1))
            q, s = quantize_fp8_grouped(source.unsqueeze(0), group)
            quantized[expert].copy_(q[0])
            grouped_scales[expert].copy_(s[0])
        packed.append((tile_fp8_weights(quantized), grouped_scales))
    return tuple(packed)


def _dequant_grouped(tiled, scale, rows, k, group):
    q = untilt_fp8_weight(tiled, rows, k).float().view(rows, k // group, group)
    return (q * scale.permute(1, 0).unsqueeze(-1)).reshape(rows, k)


def reference_routed_grouped(tokens, x, ids, weights, w1_tiled, s1,
                             w2_tiled, s2, *, rank, local_experts,
                             intermediate, clamp, group):
    hidden = x.size(1)
    if tokens == 0:
        return torch.empty((0, hidden), dtype=torch.bfloat16, device=x.device)
    xq, xs = quantize_int8_activation(x[:tokens])
    xd = xq.float() * xs
    slots = ids[:tokens].reshape(-1)
    local = slots - rank * local_experts
    flat_t = torch.arange(tokens, device=x.device).repeat_interleave(ids.size(1))
    flat_w = weights[:tokens].reshape(-1)
    out = torch.zeros((tokens, hidden), dtype=torch.float32, device=x.device)
    for e in range(local_experts):
        mask = local == e
        if not bool(mask.any()):
            continue
        rows = flat_t[mask]
        w1 = _dequant_grouped(w1_tiled[e], s1[e], 2 * intermediate, hidden, group)
        w2 = _dequant_grouped(w2_tiled[e], s2[e], hidden, intermediate, group)
        gate_up = (xd[rows] @ w1.T).to(torch.bfloat16).float()
        gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
        gate = gate.clamp_max(clamp)
        up = up.clamp(-clamp, clamp)
        act = (gate * torch.sigmoid(gate)) * up
        aq, asc = quantize_int8_activation(act.bfloat16())
        ad = aq.float() * asc
        down = (ad @ w2.T).to(torch.bfloat16)
        out.index_add_(0, rows, down.float() * flat_w[mask].unsqueeze(1))
    return out.to(torch.bfloat16)


_CODE4_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def code4_weight(pair, e):
    """The per-channel E2M1 values the kernel's constant table reconstitutes."""
    w = dequantize_mxfp4(pair[0][e:e + 1], pair[1][e:e + 1])[0]
    nib, ch = code4_quantize(w)
    mag = torch.tensor(_CODE4_MAG, device=w.device)[(nib & 7).long()]
    sign = torch.where((nib & 8) != 0, -1.0, 1.0)
    return (mag * sign) * ch.unsqueeze(1)


def reference_routed(tokens, x, ids, weights, codes1, scales1, codes2, scales2, *,
                     rank, local_experts, intermediate, clamp, mxfp4=None,
                     code4=None):
    hidden = x.size(1)
    if tokens == 0:
        return torch.empty((0, hidden), dtype=torch.bfloat16, device=x.device)
    xq, xs = quantize_int8_activation(x[:tokens])
    xd = xq.float() * xs
    slots = ids[:tokens].reshape(-1)
    local = slots - rank * local_experts
    flat_t = torch.arange(tokens, device=x.device).repeat_interleave(ids.size(1))
    flat_w = weights[:tokens].reshape(-1)
    out = torch.zeros((tokens, hidden), dtype=torch.float32, device=x.device)
    for e in range(local_experts):
        mask = local == e
        if not bool(mask.any()):
            continue
        rows = flat_t[mask]
        if code4 is not None:
            # Per-channel 4-bit: the kernel's table holds the E2M1 code points,
            # so the reference requantises the source the same way.
            w1 = code4_weight(code4[0], e)
        elif mxfp4 is not None:
            # The native MXFP4 path keeps the source block scales, so the
            # reference has to use the same weights instead of the per-channel
            # INT4 requantisation.
            w1 = dequantize_mxfp4(mxfp4[0][0][e:e + 1],
                                  mxfp4[0][1][e:e + 1])[0]
        else:
            w1 = sign_extend_u4(codes1[e]).float() * scales1[e].unsqueeze(1)
        gate_up = (xd[rows] @ w1.T).to(torch.bfloat16).float()
        gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
        gate = gate.clamp_max(clamp)
        up = up.clamp(-clamp, clamp)
        act = (gate * torch.sigmoid(gate)) * up
        aq, asc = quantize_int8_activation(act.bfloat16())
        ad = aq.float() * asc
        if code4 is not None:
            w2 = code4_weight(code4[1], e)
        elif mxfp4 is not None:
            w2 = dequantize_mxfp4(mxfp4[1][0][e:e + 1],
                                  mxfp4[1][1][e:e + 1])[0]
        else:
            w2 = sign_extend_u4(codes2[e]).float() * scales2[e].unsqueeze(1)
        down = (ad @ w2.T).to(torch.bfloat16)
        out.index_add_(0, rows, down.float() * flat_w[mask].unsqueeze(1))
    return out.to(torch.bfloat16)


def reference_shared(tokens, shared_x, weights, intermediate, clamp):
    if tokens == 0:
        return None
    hidden = shared_x.size(1)
    (w1, s1), (w2, s2) = weights
    d1 = (w1.float() * s1).to(torch.bfloat16)
    d2 = (w2.float() * s2).to(torch.bfloat16)
    gate_up = shared_x[:tokens] @ d1.T
    gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
    gate = gate.clamp_max(clamp)
    up = up.clamp(-clamp, clamp)
    act = (gate * torch.sigmoid(gate)) * up
    return act @ d2.T


def _cosine(left, right):
    left = left.float().flatten().double()
    right = right.float().flatten().double()
    norm = left.norm() * right.norm()
    return float((left.dot(right) / norm).clamp(-1., 1.)) if norm else 1.


def _relative_error(actual, expected):
    expected_norm = expected.float().norm()
    if not expected_norm:
        return 0.
    return float((actual.float() - expected.float()).norm() / expected_norm)


def _eplb_expected_stats(meta, num_logical, topk, ranks, rank, local,
                         gathered_ids, tokens):
    """Per-physical-slot route counts for this rank, same lookup as the kernel.

    Every rank's tokens can land on this rank's slots, so all sources are
    counted with the (token, slot, source rank) key the kernels use.  A
    replicated expert is only split across its copies when its global route
    count exceeds the kernel's single-pass threshold.
    """
    words = meta.detach().cpu().numpy().astype(np.uint32)
    counts = np.zeros(local, dtype=np.int64)
    low, high = rank * local, (rank + 1) * local
    flats = [ids[:tokens].reshape(-1).cpu().numpy()
             for ids in gathered_ids]
    global_counts = np.zeros(num_logical, dtype=np.int64)
    for flat in flats:
        valid = (flat >= 0) & (flat < num_logical)
        global_counts += np.bincount(flat[valid].astype(np.int64),
                                     minlength=num_logical)
    for source, flat in enumerate(flats):
        for i, value in enumerate(flat):
            expert = int(value)
            if expert < 0 or expert >= num_logical:
                continue
            token, slot = divmod(i, topk)
            head = int(words[expert])
            cnt, base = head >> 16, head & 0xffff
            off = 0
            if cnt > 1 and global_counts[expert] > 32:
                off = (token * topk + slot + source) % cnt
            idx = base + off
            word = int(words[num_logical + (idx >> 1)])
            phy = (word >> ((idx & 1) * 16)) & 0xffff
            if low <= phy < high:
                counts[phy - low] += 1
    return torch.from_numpy(counts).to(torch.int32)


def check(args, group, *, routed_precision, shared):
    rank, ranks = group.rank(), group.size()
    hidden, intermediate, num_experts, topk = MODEL_PRESETS[args.model]
    if args.experts is not None:
        num_experts = args.experts
    if num_experts % ranks:
        raise ValueError('experts must be divisible by the EP size')
    local_experts = num_experts // ranks
    geometry = (hidden, intermediate, num_experts, topk)
    x, ids, weights, routed, shared_weights, shared_x = workload(
        rank, ranks, args.capacity, geometry, shared=shared)

    native = selected_backend() == 'native'
    use_code4 = native and code4_enabled()
    use_mxfp4 = native and mxfp4_enabled() and not use_code4
    grouped = getattr(args, 'routed_fp8_group', None)
    eplb_extra = int(getattr(args, 'eplb_extra', 0) or 0)
    eplb_meta = None
    phy2log = None
    if eplb_extra:
        if ranks != 8:
            raise ValueError('fused EPLB supports 8 ranks only')
        if grouped:
            raise ValueError('fused EPLB does not support grouped FP8 weights')
        if eplb_extra % 8 or num_experts % 8:
            raise ValueError('EPLB needs logical experts and replicas in multiples of 8')
        num_physical = num_experts + eplb_extra
        loads = np.ones(num_experts, dtype=np.float64)
        loads[::4] = 2.0      # deterministic hot set
        phy2log, eplb_meta = hcu_eplb_plan(loads, num_experts, num_physical, ranks)
        sharded = hcu_eplb_shard(group, (*routed[0], *routed[1]), phy2log, num_experts)
        routed_packed = ((sharded[0], sharded[1]), (sharded[2], sharded[3]))
        slot_experts = num_physical // ranks
    else:
        num_physical = num_experts
        routed_packed = routed
        slot_experts = local_experts
    if grouped:
        if grouped != 128:
            raise ValueError('grouped FP8 routed weights support K128 only')
        if not native:
            raise ValueError('grouped FP8 routed weights need the native backend')
        packed = _grouped_pack(routed, grouped)
        codes1 = scales1 = codes2 = scales2 = None
    elif use_code4:
        packed = pack_hcu_code4_weights(routed_packed[0], routed_packed[1])
        codes1 = scales1 = codes2 = scales2 = None
    elif use_mxfp4:
        # Native default: keep the checkpoint's MXFP4 K32 block scales.
        packed = pack_hcu_weights_from_mxfp4(routed_packed[0], routed_packed[1])
        codes1 = scales1 = codes2 = scales2 = None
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
        packed = pack_hcu_weights_from_u4((pack_codes1, pack_scales1),
                                          (pack_codes2, pack_scales2),
                                          capacity=args.capacity)
    if local_experts == 1 and not grouped and not eplb_extra:
        # Exercise the public transform on the cheap smoke geometry.
        public = transform_weights_for_gc_moe_hcu(*routed)
        if not all(torch.equal(a, b) for left, right in zip(public, packed)
                   for a, b in zip(left, right)):
            raise RuntimeError('public HCU weight transform differs from the packed reference')
    workspace = get_symm_buffer_for_gc_moe_hcu(
        group, num_physical, args.capacity, topk, hidden, intermediate,
        num_shared_experts=int(shared), shared_fp8_fp8_ptpc=shared,
        routed_precision=routed_precision,
        eplb_meta=eplb_meta,
        num_logical_experts=(num_experts if eplb_meta is not None else None))
    decode = ROUTED_OPERATORS[routed_precision]
    stats = torch.zeros(slot_experts, dtype=torch.int32, device='cuda')
    gathered_ids = None
    if eplb_meta is not None:
        gathered_ids = [None] * ranks
        dist.all_gather_object(gathered_ids, ids.cpu())
    results = []
    try:
        for tokens in args.tokens:
            tokens = min(tokens, args.capacity)
            workspace.x[:tokens].copy_(x[:tokens])
            workspace.topk_idx[:tokens].copy_(ids[:tokens])
            workspace.topk_weights[:tokens].copy_(weights[:tokens])
            if shared:
                workspace.shared_x[:tokens].copy_(shared_x[:tokens])
            storage = torch.empty(args.capacity * hidden + 2, dtype=torch.bfloat16, device='cuda')
            offset = tokens % 2
            out = storage[offset:offset + args.capacity * hidden].view(args.capacity, hidden)[:tokens]
            storage.fill_(float('nan'))
            before = stats.clone()
            shared_kwargs = {}
            if shared:
                shared_kwargs = dict(shared_l1_weights=shared_weights[0],
                                     shared_l2_weights=shared_weights[1])
            decode_kwargs = dict(activation_clamp=args.clamp,
                                 num_tokens_bound=args.capacity,
                                 **shared_kwargs)
            if grouped:
                decode_kwargs['recipe'] = (1, 1, grouped)
            decode(out, *packed, workspace, stats, **decode_kwargs)
            torch.cuda.synchronize()

            if grouped:
                expected = reference_routed_grouped(
                    tokens, x, ids, weights, packed[0][0], packed[0][1],
                    packed[1][0], packed[1][1], rank=rank,
                    local_experts=local_experts, intermediate=intermediate,
                    clamp=args.clamp, group=grouped)
            else:
                expected = reference_routed(
                    tokens, x, ids, weights, codes1, scales1, codes2, scales2,
                    mxfp4=(routed if use_mxfp4 else None),
                    code4=(routed if use_code4 else None),
                    rank=rank, local_experts=local_experts,
                    intermediate=intermediate, clamp=args.clamp)
            if shared:
                shared_out = reference_shared(
                    tokens, shared_x, shared_weights, intermediate, args.clamp)
                if shared_out is not None:
                    expected = (expected.float() + shared_out.float()).to(torch.bfloat16)

            actual = out
            if args.debug and tokens:
                print(f'rank={rank} actual={actual[0, :4].tolist()} '
                      f'expected={expected[0, :4].tolist()}', flush=True)
            if eplb_meta is not None:
                expected_stats = (
                    _eplb_expected_stats(eplb_meta, num_experts, topk, ranks, rank,
                                         slot_experts, gathered_ids, tokens)
                    if tokens else torch.zeros(slot_experts, dtype=torch.int32))
            else:
                local_slots = (ids[:tokens].reshape(-1) - rank * local_experts)
                expected_stats = (torch.bincount(
                    local_slots.cpu(), minlength=local_experts) if tokens else
                    torch.zeros(local_experts, dtype=torch.int64)).to(torch.int32)
            guard = (bool(torch.isnan(storage[:offset]).all())
                     and bool(torch.isnan(storage[offset + actual.numel():]).all()))
            checks = torch.tensor([
                torch.isfinite(actual).all(),
                guard,
                torch.equal((stats - before).cpu(), expected_stats),
                torch.equal(workspace.x[:tokens], x[:tokens]),
                torch.equal(workspace.topk_idx[:tokens], ids[:tokens]),
                torch.equal(workspace.topk_weights[:tokens], weights[:tokens]),
            ], dtype=torch.int32, device='cpu')
            error = float((actual.float() - expected.float()).abs().max()) if tokens else 0.
            cosine = _cosine(actual, expected) if tokens else 1.
            relative = _relative_error(actual, expected) if tokens else 0.
            # The default BM16 path uses per-token activation scales and a
            # different accumulation order than the reference GEMMs.  BM64
            # agrees more tightly; keep the production default as the gate.
            passed = bool(checks.all()) and cosine > 0.995 and error < 1e-2
            rank_counts = torch.tensor([int(passed), int(bool(checks[0]))],
                                       dtype=torch.int32, device='cpu')
            dist.all_reduce(rank_counts, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(checks, op=dist.ReduceOp.MIN, group=group)
            lowest = torch.tensor([cosine], dtype=torch.float64, device='cpu')
            dist.all_reduce(lowest, op=dist.ReduceOp.MIN, group=group)
            highest = torch.tensor([error, relative], dtype=torch.float64, device='cpu')
            dist.all_reduce(highest, op=dist.ReduceOp.MAX, group=group)
            all_passed = (bool(checks.all()) and int(rank_counts[0]) == ranks
                          and float(lowest.item()) > 0.995
                          and float(highest[0].item()) < 1e-2
                          and float(highest[1].item()) < 0.1)
            result = dict(tokens=tokens, cosine=float(lowest.item()),
                          max_abs=float(highest[0].item()),
                          relative=float(highest[1].item()),
                          passed=all_passed,
                          finite=bool(checks[0]), output_guard=bool(checks[1]),
                          stats=bool(checks[2]), inputs=bool(checks[3:].all()),
                          rank_passes=int(rank_counts[0]))
            results.append(result)
            if rank == 0:
                print(json.dumps(result), flush=True)
        return results
    finally:
        workspace.destroy()


def main(*, routed_precision, shared=False):
    parser = argparse.ArgumentParser(
        description=f'HCU {ROUTED_PRECISION_LABELS[routed_precision].upper()} '
                    f'{"fused SE" if shared else "routed"} accuracy against a torch reference.')
    parser.add_argument('--model', choices=MODEL_PRESETS, default='dsv4.1-flash')
    parser.add_argument('--experts', type=int, default=None,
                        help='override the preset expert count (use 8 for a quick smoke)')
    parser.add_argument('--routed-fp8-group', type=int, default=None,
                        help='requantize routed experts to FP8 with this K group '
                             '(native backend only)')
    parser.add_argument('--eplb-extra', type=int, default=0,
                        help='enable fused EPLB with this many extra physical slots '
                             '(multiple of 8, 8 ranks, native backend)')
    parser.add_argument('--capacity', type=int, default=64)
    parser.add_argument('--tokens', type=int, nargs='+', default=DEFAULT_TOKENS)
    parser.add_argument('--clamp', type=float, default=10.0)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--output-json', type=Path)
    args = parser.parse_args()
    if min(args.tokens) < 0 or max(args.tokens) > args.capacity:
        parser.error('token counts must fit the capacity')
    group = init_dist()
    try:
        results = check(args, group, routed_precision=routed_precision, shared=shared)
        all_pass = all(row['passed'] for row in results)
        if args.output_json and group.rank() == 0:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(results, indent=2) + '\n')
        if not all_pass:
            raise SystemExit(1)
    finally:
        dist.destroy_process_group()