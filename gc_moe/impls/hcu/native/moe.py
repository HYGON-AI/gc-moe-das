"""Native HCU MoE decode: dispatch, local expert HIP kernels, combine.

Expert math (INT8 row quantization, W4A8 grouped GEMMs, SwiGLU quantization
and the final weighted combine) runs in the HIP kernels compiled from
``decode.cu``.  The native path prefers an RCCL subgroup for device
collectives and falls back to the process group's host collectives when RCCL
is unavailable.
"""

import ctypes
import os

import torch
import torch.distributed as dist


def _check(lib, status, name):
    if status:
        raise RuntimeError(f'native HCU {name} failed with HIP status {status}')


def _stream(device):
    return ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)


def _run_experts_from_fp8(sym_buffer, l1_weights, l2_weights, activation_clamp,
                          offsets, use_lds=False, use_grouped_lds=False,
                          fast_lds=False, fast_direct=False, sk_warps=0,
                          n96=False):
    lib = sym_buffer._native_lib
    stream = _stream(sym_buffer.device)
    device = sym_buffer.device
    hidden = sym_buffer.hidden
    intermediate = sym_buffer.intermediate_hidden
    local_experts = sym_buffer.layout.local_experts
    max_routes = sym_buffer._native_route_src.numel()
    # Large EP groups have few rows per expert, so a single M tile is enough
    # and the smaller register footprint gives more waves in flight.  Grouped
    # FP8 weights carry FP32 K128 scales and use the per-group accumulator.
    grouped = l1_weights[1].dim() == 3
    fused_l1 = (not grouped and local_experts >= 8)
    if grouped:
        grouped_lds = (use_grouped_lds and (hidden & 127) == 0
                       and (intermediate & 127) == 0)
        gemm = (lib.hcu_fp8_gemm_grouped_lds if grouped_lds
                else lib.hcu_fp8_gemm_grouped)
        l1_gemm = lib.hcu_fp8_gemm_l1
        l2_gemm = gemm
    elif local_experts >= 8:
        gemm = lib.hcu_fp8_gemm_small
    else:
        gemm = lib.hcu_fp8_gemm
    if not grouped:
        reg_layout = os.environ.get('GC_MOE_HCU_REG_LAYOUT', '1') != '0'
        # The persistent scheduler is slower than the hardware CTA scheduler
        # once B is register-direct.  PERSIST alone keeps the best plain
        # kernel; forcing the persistent variants requires the explicit
        # PERSIST_KERNEL switch.
        persist_kernel = (os.environ.get('GC_MOE_HCU_PERSIST_KERNEL') == '1')
        # N64 covers two consecutive N32 blocks; it reads the same packed
        # weights and needs N % 64 == 0 and K % 256 == 0 for both GEMMs.
        ntile_env = os.environ.get('GC_MOE_HCU_NTILE', 'auto')
        n64x = (ntile_env != '32' and (hidden & 255) == 0
                and (intermediate & 255) == 0)
        # N96 covers three adjacent N32 blocks.  Only L1 (2 * intermediate)
        # is divisible by 96 for these shapes, and the kernel wins only once
        # experts average at least 12 routed rows; below that N64 is better.
        high_rows = n96 or ntile_env in ('96', '128')
        n96x = (ntile_env in ('auto', '96') and fused_l1 and sk_warps
                and high_rows
                and (intermediate % 48) == 0 and (hidden & 255) == 0)
        # N128 covers four adjacent N32 blocks.  Both GEMMs divide 128 for
        # these shapes; it is used for L2 in the high-row regime and for L1
        # when forced with GC_MOE_HCU_NTILE=128.
        n128_l2 = (ntile_env in ('auto', '128')
                   and (high_rows or ntile_env == '128')
                   and (hidden % 128) == 0 and (intermediate & 255) == 0)
        n128_l1 = (ntile_env == '128' and fused_l1 and sk_warps
                   and (intermediate % 64) == 0 and (hidden & 255) == 0)
        # Multi-M-tile grouping shares each B fragment between the M tiles.
        # MTILE=3 (default) uses the N96 hybrid: groups of three run the MT3
        # schedule, trailing one/two-tile groups keep MT2.  MTILE=2 keeps the
        # old MT2 kernels, MTILE=1 / MT2=0 drops to single-M.
        mtile = os.environ.get('GC_MOE_HCU_MTILE', '3')
        if os.environ.get('GC_MOE_HCU_MT2') == '0':
            mtile = '1'
        if (reg_layout and (hidden & 31) == 0 and (intermediate & 31) == 0):
            if fused_l1 and persist_kernel and fast_lds:
                l1_gemm = lib.hcu_fp8_gemm_l1_reg_part
                l2_gemm = lib.hcu_fp8_gemm_lds_reg_static
            elif fused_l1 and persist_kernel and fast_direct:
                l1_gemm = lib.hcu_fp8_gemm_l1_reg_fastd
                l2_gemm = lib.hcu_fp8_gemm_lds_reg_fastd
            elif fused_l1 and sk_warps and n128_l1:
                l1_gemm = lib.hcu_fp8_gemm_l1_n128x
                if n128_l2:
                    if mtile == '3':
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128mt3
                    elif mtile == '2':
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128m
                    else:
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128x
                else:
                    l2_gemm = (lib.hcu_fp8_gemm_lds_n64x if n64x
                               else lib.hcu_fp8_gemm_lds_sk4k4)
            elif fused_l1 and sk_warps and n96x:
                if mtile == '3':
                    l1_gemm = lib.hcu_fp8_gemm_l1_n96h
                elif mtile == '2':
                    l1_gemm = lib.hcu_fp8_gemm_l1_n96m
                else:
                    l1_gemm = lib.hcu_fp8_gemm_l1_n96
                if n128_l2:
                    if mtile == '3':
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128mt3
                    elif mtile == '2':
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128m
                    else:
                        l2_gemm = lib.hcu_fp8_gemm_lds_n128x
                else:
                    l2_gemm = (lib.hcu_fp8_gemm_lds_n64x if n64x
                               else lib.hcu_fp8_gemm_lds_sk4k4)
            elif fused_l1 and sk_warps and n64x:
                l1_gemm = lib.hcu_fp8_gemm_l1_n64x
                l2_gemm = lib.hcu_fp8_gemm_lds_n64x
            elif fused_l1 and sk_warps:
                l1_gemm = lib.hcu_fp8_gemm_l1_sk4k4
                l2_gemm = lib.hcu_fp8_gemm_lds_sk4k4
            elif fused_l1:
                l1_gemm = lib.hcu_fp8_gemm_l1_reg
                l2_gemm = lib.hcu_fp8_gemm_lds_reg
            else:
                gemm = lib.hcu_fp8_gemm_lds_reg
                l2_gemm = lib.hcu_fp8_gemm_lds_reg
        else:
            use_lds = (use_lds and fused_l1 and (hidden & 63) == 0
                       and (intermediate & 63) == 0)
            if use_lds:
                l1_gemm = (lib.hcu_fp8_gemm_l1_part if fast_lds
                           else lib.hcu_fp8_gemm_l1_lds)
                l2_gemm = (lib.hcu_fp8_gemm_lds_static if fast_lds
                           else lib.hcu_fp8_gemm_lds)
            elif (fast_direct and fused_l1 and (hidden & 31) == 0
                  and (intermediate & 31) == 0):
                l1_gemm = lib.hcu_fp8_gemm_l1_fastd
                l2_gemm = lib.hcu_fp8_gemm_lds_fastd
            else:
                l1_gemm = lib.hcu_fp8_gemm_l1
                l2_gemm = gemm
            w1_tile = os.environ.get('GC_MOE_HCU_W1_TILE')
            if fused_l1 and w1_tile == '64':
                l1_gemm = lib.hcu_fp8_gemm_l1_n64
            elif fused_l1 and w1_tile == '128':
                l1_gemm = lib.hcu_fp8_gemm_l1_n128

    offsets_device = offsets if offsets.device.type == 'cuda' else offsets.to(device)
    gate_up = sym_buffer._native_gate_up
    if fused_l1:
        _check(lib, l1_gemm(
            ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
            ctypes.c_void_p(l1_weights[0].data_ptr()),
            ctypes.c_void_p(l1_weights[1].data_ptr()),
            ctypes.c_void_p(offsets_device.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            local_experts, hidden, 2 * intermediate,
            float(activation_clamp), stream), 'l1 fused gemm')
    else:
        _check(lib, gemm(
            ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
            ctypes.c_void_p(l1_weights[0].data_ptr()),
            ctypes.c_void_p(l1_weights[1].data_ptr()),
            ctypes.c_void_p(offsets_device.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            local_experts, hidden, 2 * intermediate, stream), 'l1 gemm')

    act_q = sym_buffer._native_act_q
    act_scale = sym_buffer._native_act_scale
    if fused_l1:
        _check(lib, lib.hcu_quantize_routes_fp8(
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(act_q.data_ptr()),
            ctypes.c_void_p(act_scale.data_ptr()),
            ctypes.c_void_p(offsets_device.data_ptr()),
            local_experts, max_routes, intermediate, stream), 'quantize mid')
    else:
        _check(lib, lib.hcu_swiglu_fp8(
            ctypes.c_void_p(gate_up.data_ptr()),
            ctypes.c_void_p(act_q.data_ptr()),
            ctypes.c_void_p(act_scale.data_ptr()),
            ctypes.c_void_p(offsets_device.data_ptr()),
            local_experts, max_routes, intermediate, float(activation_clamp),
            stream), 'swiglu')

    down = sym_buffer._native_down
    _check(lib, l2_gemm(
        ctypes.c_void_p(act_q.data_ptr()),
        ctypes.c_void_p(act_scale.data_ptr()),
        ctypes.c_void_p(l2_weights[0].data_ptr()),
        ctypes.c_void_p(l2_weights[1].data_ptr()),
        ctypes.c_void_p(offsets_device.data_ptr()),
        ctypes.c_void_p(down.data_ptr()),
        local_experts, intermediate, hidden, stream), 'l2 gemm')
    return down


def _run_experts(sym_buffer, l1_weights, l2_weights, activation_clamp,
                 x_grouped, offsets, rows_total):
    if rows_total == 0:
        return None
    lib = sym_buffer._native_lib
    stream = _stream(sym_buffer.device)
    _check(lib, lib.hcu_quantize_rows_fp8(
        ctypes.c_void_p(x_grouped.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
        rows_total, sym_buffer.hidden, stream), 'quantize x')
    return _run_experts_from_fp8(
        sym_buffer, l1_weights, l2_weights, activation_clamp, offsets,
        n96=rows_total >= sym_buffer.layout.local_experts * 12)


def _decode_gpu_comm(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats):
    ranks = sym_buffer.layout.ranks
    capacity = sym_buffer.num_max_tokens_per_rank
    topk = sym_buffer.num_topk
    hidden = sym_buffer.hidden
    local_experts = sym_buffer.layout.local_experts
    tokens = y.size(0)
    device = sym_buffer.device
    lib = sym_buffer._native_lib
    stream = _stream(device)
    comm = sym_buffer._comm

    x_full = torch.zeros((capacity, hidden), dtype=torch.bfloat16, device=device)
    if tokens:
        x_full[:tokens].copy_(sym_buffer.x[:tokens])
    ids = sym_buffer.topk_idx
    weights = sym_buffer.topk_weights
    count = torch.tensor([tokens], dtype=torch.int32, device=device)

    x_g = [torch.empty_like(x_full) for _ in range(ranks)]
    ids_g = [torch.empty_like(ids) for _ in range(ranks)]
    count_g = [torch.empty_like(count) for _ in range(ranks)]
    dist.all_gather(x_g, x_full, group=comm)
    dist.all_gather(ids_g, ids, group=comm)
    dist.all_gather(count_g, count, group=comm)
    counts_tokens = torch.cat(count_g).cpu().tolist()

    low = sym_buffer.rank_idx * local_experts
    high = low + local_experts
    src_parts, tok_parts, slot_parts, exp_parts = [], [], [], []
    x_parts = []
    for source, count_r in enumerate(counts_tokens):
        if count_r == 0:
            continue
        ids_r = ids_g[source][:count_r]
        valid = (ids_r >= low) & (ids_r < high)
        coords = valid.nonzero(as_tuple=False)
        if coords.numel() == 0:
            continue
        rows, slots = coords[:, 0], coords[:, 1]
        src_parts.append(torch.full((rows.numel(),), source, dtype=torch.int64, device=device))
        tok_parts.append(rows)
        slot_parts.append(slots)
        exp_parts.append(ids_r[rows, slots] - low)
        x_parts.append(x_g[source][rows])

    if src_parts:
        src = torch.cat(src_parts)
        tok = torch.cat(tok_parts)
        slot = torch.cat(slot_parts)
        exp = torch.cat(exp_parts)
        order = torch.argsort(exp, stable=True)
        src, tok, slot, exp = src[order], tok[order], slot[order], exp[order]
        x_grouped = torch.cat(x_parts)[order]
        counts_cpu = torch.bincount(exp.cpu(), minlength=local_experts)
        counts = counts_cpu.to(device)
        offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
        offsets[1:] = counts_cpu.cumsum(0).to(torch.int32)
        rows_total = src.numel()
        max_rows = int(counts_cpu.max().item())
    else:
        src = tok = slot = None
        counts = torch.zeros(local_experts, dtype=torch.int64, device=device)
        offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
        rows_total = 0
        max_rows = 0

    down = _run_experts(sym_buffer, l1_weights, l2_weights, activation_clamp,
                        x_grouped if rows_total else None,
                        offsets, rows_total)

    contrib = sym_buffer._native_contrib
    contrib.zero_()
    if rows_total:
        flat = ((src * capacity + tok) * topk + slot)
        contrib.view(-1, hidden).index_copy_(0, flat, down.float())
    dist.all_reduce(contrib, group=comm)
    if tokens:
        _check(lib, lib.hcu_combine(
            ctypes.c_void_p(contrib[sym_buffer.rank_idx, :tokens].data_ptr()),
            ctypes.c_void_p(sym_buffer.topk_weights.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            tokens, topk, hidden, stream), 'combine')

    if stats is not None:
        stats.add_(counts.to(device=stats.device, dtype=stats.dtype))


def _decode_host_comm(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats):
    ranks = sym_buffer.layout.ranks
    capacity = sym_buffer.num_max_tokens_per_rank
    topk = sym_buffer.num_topk
    hidden = sym_buffer.hidden
    local_experts = sym_buffer.layout.local_experts
    tokens = y.size(0)
    device = sym_buffer.device
    lib = sym_buffer._native_lib
    stream = _stream(device)

    gathered = [None] * ranks
    dist.all_gather_object(
        gathered,
        (tokens, sym_buffer.x[:tokens].cpu(), sym_buffer.topk_idx.cpu()),
        group=sym_buffer.group)

    low = sym_buffer.rank_idx * local_experts
    high = low + local_experts
    src_parts, tok_parts, slot_parts, exp_parts = [], [], [], []
    x_parts = []
    for source, (count, qx, ids) in enumerate(gathered):
        ids = ids[:count]
        valid = (ids >= low) & (ids < high)
        coords = valid.nonzero(as_tuple=False)
        if coords.numel() == 0:
            continue
        rows, slots = coords[:, 0], coords[:, 1]
        src_parts.append(torch.full((rows.numel(),), source, dtype=torch.int64))
        tok_parts.append(rows)
        slot_parts.append(slots)
        exp_parts.append(ids[rows, slots] - low)
        x_parts.append(qx[rows])

    if src_parts:
        src = torch.cat(src_parts)
        tok = torch.cat(tok_parts)
        slot = torch.cat(slot_parts)
        exp = torch.cat(exp_parts)
        order = torch.argsort(exp, stable=True)
        src, tok, slot, exp = src[order], tok[order], slot[order], exp[order]
        x_grouped = torch.cat(x_parts)[order].to(device)
        counts = torch.bincount(exp, minlength=local_experts)
        offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
        offsets[1:] = counts.cumsum(0).to(torch.int32)
        rows_total = src.numel()
        max_rows = int(counts.max().item())
    else:
        src = tok = slot = None
        counts = torch.zeros(local_experts, dtype=torch.int64)
        offsets = torch.zeros(local_experts + 1, dtype=torch.int32)
        rows_total = 0
        max_rows = 0

    down = _run_experts(sym_buffer, l1_weights, l2_weights, activation_clamp,
                        x_grouped if rows_total else None,
                        offsets, rows_total)

    contrib = sym_buffer._native_contrib
    contrib.zero_()
    if rows_total:
        flat = ((src * capacity + tok) * topk + slot)
        contrib.view(-1, hidden).index_copy_(0, flat, down.cpu().float())
    dist.all_reduce(contrib, op=dist.ReduceOp.SUM, group=sym_buffer.group)
    if tokens:
        local = sym_buffer._native_local_contrib[:tokens]
        local.copy_(contrib[sym_buffer.rank_idx, :tokens])
        _check(lib, lib.hcu_combine(
            ctypes.c_void_p(local.data_ptr()),
            ctypes.c_void_p(sym_buffer.topk_weights.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            tokens, topk, hidden, stream), 'combine')

    if stats is not None:
        stats.add_(counts.to(device=stats.device, dtype=stats.dtype))


def _decode_ipc(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats):
    state = sym_buffer._ipc_state
    ranks = sym_buffer.layout.ranks
    rank = sym_buffer.rank_idx
    capacity = sym_buffer.num_max_tokens_per_rank
    topk = sym_buffer.num_topk
    hidden = sym_buffer.hidden
    local_experts = sym_buffer.layout.local_experts
    tokens = y.size(0)
    device = sym_buffer.device
    lib = sym_buffer._native_lib
    stream = _stream(device)
    max_routes = sym_buffer._native_route_src.numel()

    if tokens:
        _check(lib, lib.hcu_copy_inputs(
            ctypes.c_void_p(sym_buffer.x.data_ptr()),
            ctypes.c_void_p(state.x_all.data_ptr()),
            ctypes.c_void_p(sym_buffer.topk_idx.data_ptr()),
            ctypes.c_void_p(state.ids_all.data_ptr()),
            tokens, hidden, topk, stream), 'copy inputs')

    state.epoch += 1
    _check(lib, lib.hcu_publish_wait(
        ctypes.c_void_p(state.flags.data_ptr()),
        ctypes.c_void_p(state.peer_flags.data_ptr()),
        rank, ranks, state.epoch, stream), 'publish wait')

    _check(lib, lib.hcu_gather_ids(
        ctypes.c_void_p(state.peer_ids.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_ids_g.data_ptr()),
        ranks, tokens * topk, stream), 'gather ids')

    counts = sym_buffer._native_route_counts
    offsets = sym_buffer._native_route_offsets
    cursor = sym_buffer._native_route_cursor
    counts.zero_()
    _check(lib, lib.hcu_count_routes(
        ctypes.c_void_p(sym_buffer._native_ids_g.data_ptr()),
        ctypes.c_void_p(counts.data_ptr()),
        rank, local_experts, ranks, tokens, topk, stream), 'count routes')
    _check(lib, lib.hcu_prefix_offsets(
        ctypes.c_void_p(counts.data_ptr()),
        ctypes.c_void_p(offsets.data_ptr()),
        ctypes.c_void_p(cursor.data_ptr()),
        local_experts, stream), 'prefix offsets')
    _check(lib, lib.hcu_build_routes(
        ctypes.c_void_p(sym_buffer._native_ids_g.data_ptr()),
        ctypes.c_void_p(cursor.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_slot.data_ptr()),
        rank, local_experts, ranks, tokens, topk, stream), 'build routes')

    _check(lib, lib.hcu_gather_rows_fp8(
        ctypes.c_void_p(state.peer_x.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
        ctypes.c_void_p(offsets.data_ptr()),
        local_experts,
        ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
        max_routes, hidden, stream), 'gather rows')

    routes = tokens * topk
    persistent = os.environ.get('GC_MOE_HCU_PERSIST') == '1'
    down = _run_experts_from_fp8(
        sym_buffer, l1_weights, l2_weights, activation_clamp, offsets,
        use_lds=routes >= local_experts * 4,
        use_grouped_lds=routes >= local_experts,
        fast_lds=persistent and routes < local_experts * 12,
        fast_direct=persistent and routes >= local_experts,
        sk_warps=(0 if os.environ.get('GC_MOE_HCU_SPLIT_K') == '0' else 4),
        n96=(routes >= local_experts * 12))

    _check(lib, lib.hcu_scatter_contrib(
        ctypes.c_void_p(state.peer_contrib.data_ptr()),
        ctypes.c_void_p(down.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_slot.data_ptr()),
        ctypes.c_void_p(offsets.data_ptr()),
        local_experts, rank, capacity, topk, hidden, max_routes, stream),
        'scatter')
    _check(lib, lib.hcu_wait_done(
        ctypes.c_void_p(state.flags.data_ptr()),
        ctypes.c_void_p(state.peer_flags.data_ptr()),
        rank, ranks, state.epoch, stream), 'wait done')

    if tokens:
        _check(lib, lib.hcu_combine_owners(
            ctypes.c_void_p(state.contrib.data_ptr()),
            ctypes.c_void_p(state.ids_all.data_ptr()),
            ctypes.c_void_p(sym_buffer.topk_weights.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            tokens, topk, hidden, ranks, local_experts, capacity, stream),
            'combine')
    if stats is not None:
        stats.add_(counts.to(dtype=stats.dtype))
    if os.environ.get('GC_MOE_HCU_IPC_DEBUG') == '1':
        torch.cuda.synchronize()
        print(f'[ipc rank {rank}] counts={counts.tolist()} '
              f'offsets={offsets.tolist()} '
              f'xmax={state.x_all.abs().max().item():.3e} '
              f'contrib={state.contrib.abs().max().item():.3e} '
              f'out={y.abs().max().item():.3e}', flush=True)

def decode(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats):
    if sym_buffer._ipc_state is not None:
        _decode_ipc(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats)
    elif sym_buffer._gpu_comm:
        _decode_gpu_comm(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats)
    else:
        _decode_host_comm(y, sym_buffer, l1_weights, l2_weights, activation_clamp, stats)