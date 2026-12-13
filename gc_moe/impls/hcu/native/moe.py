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
                          sk_warps=0, hot_rows=False, dense_rows=False,
                          scatter=None):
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
    mxfp4 = len(l1_weights) == 3      # (nibbles, exponent shifts, scale)
    # Per-channel 4-bit codes: one nibble stream plus one scale per channel, so
    # the tuple has two entries and half the bytes of the FP8 path.
    code4 = (not mxfp4 and len(l1_weights) == 2
             and l1_weights[0].element_size() == 1
             and l1_weights[0].numel() * 2
             == local_experts * (2 * intermediate) * hidden)
    # The MXFP4 exponent array is also 3-D, so it must not look like the
    # grouped FP8 scale layout.
    grouped = l1_weights[1].dim() == 3 and not mxfp4
    fused_l1 = (not grouped and local_experts >= 8)
    # GEMM selection ladder, first match wins:
    #   grouped weights  -> grouped FP8 (K128 scales), L1 generic
    #   non-fused L1     -> plain per-expert GEMM for gate/up
    #   register layout  -> N128 hybrid/MT2/single-M, N64, N32 split-K
    #   LDS layout       -> LDS-staged pair, else the generic pair
    if grouped:
        grouped_lds = (use_grouped_lds and (hidden & 127) == 0
                       and (intermediate & 127) == 0)
        plain_gemm = (lib.hcu_fp8_gemm_grouped_lds if grouped_lds
                      else lib.hcu_fp8_gemm_grouped)
        l1_gemm = lib.hcu_gemm_l1
        l2_gemm = plain_gemm
    elif local_experts >= 8:
        plain_gemm = lib.hcu_fp8_gemm_small
    else:
        plain_gemm = lib.hcu_fp8_gemm
    if not grouped:
        reg_layout = os.environ.get('GC_MOE_HCU_REG_LAYOUT', '1') != '0'
        # N64 covers two consecutive N32 blocks; it reads the same packed
        # weights and needs N % 64 == 0 and K % 256 == 0 for both GEMMs.
        ntile_env = os.environ.get('GC_MOE_HCU_NTILE', 'auto')
        if ntile_env == '96':
            # Retired N96 maps to auto (N128 high-row path).
            ntile_env = 'auto'
        n64_ok = (ntile_env != '32' and (hidden & 255) == 0
                  and (intermediate & 255) == 0)
        # The high-row path uses N128 for both layers: four adjacent N32
        # blocks per CTA.  L1 also needs 2 * intermediate divisible by 128.
        # It activates once experts average at least 12 routed rows; below
        # that N64 is better.
        high_rows = hot_rows or ntile_env == '128'
        n128_l1 = (ntile_env in ('auto', '128') and fused_l1 and sk_warps
                   and high_rows
                   and (intermediate % 64) == 0 and (hidden & 255) == 0)
        n128_l2 = (ntile_env in ('auto', '128') and high_rows
                   and (hidden % 128) == 0 and (intermediate & 255) == 0)
        # Multi-M-tile grouping shares each B fragment between the M tiles.
        # MTILE=3 (default) uses the N128 hybrid: groups of three run the MT3
        # schedule, trailing one/two-tile groups keep MT2.  MTILE=2 uses the
        # MT2-only N128 kernel, MTILE=1 / MT2=0 drops to single-M.
        mtile = os.environ.get('GC_MOE_HCU_MTILE', '3')
        if os.environ.get('GC_MOE_HCU_MT2') == '0':
            mtile = '1'
        if (reg_layout and (hidden & 31) == 0 and (intermediate & 31) == 0):
            if fused_l1 and sk_warps and n128_l1:
                if mtile == '3':
                    l1_gemm = lib.hcu_gemm_l1_n128_hybrid
                elif mtile == '2':
                    l1_gemm = lib.hcu_gemm_l1_n128_mt2
                else:
                    l1_gemm = lib.hcu_gemm_l1_n128
                if n128_l2:
                    if mtile == '3':
                        l2_gemm = lib.hcu_gemm_l2_n128_mt3i
                    elif mtile == '2':
                        l2_gemm = lib.hcu_gemm_l2_n128_mt2
                    else:
                        l2_gemm = lib.hcu_gemm_l2_n128
                else:
                    l2_gemm = (lib.hcu_gemm_l2_n64 if n64_ok
                               else lib.hcu_gemm_l2_n32_sk)
            elif fused_l1 and sk_warps and n64_ok:
                l1_gemm = lib.hcu_gemm_l1_n64
                l2_gemm = lib.hcu_gemm_l2_n64
            elif fused_l1 and sk_warps:
                l1_gemm = lib.hcu_gemm_l1_n32_sk
                l2_gemm = lib.hcu_gemm_l2_n32_sk
            elif fused_l1:
                l1_gemm = lib.hcu_gemm_l1_reg
                l2_gemm = lib.hcu_gemm_l2_reg
            else:
                gemm = lib.hcu_gemm_l2_reg
                l2_gemm = lib.hcu_gemm_l2_reg
        else:
            # Non register-direct fallback: the LDS-staged pair is only valid
            # when the fused L1 output can be blocked by 64 columns.
            use_lds = (use_lds and fused_l1 and (hidden & 63) == 0
                       and (intermediate & 63) == 0)
            if use_lds:
                l1_gemm = lib.hcu_gemm_l1_lds
                l2_gemm = lib.hcu_gemm_l2
            else:
                l1_gemm = lib.hcu_gemm_l1
                l2_gemm = plain_gemm

    if mxfp4 or code4:
        # 4-bit weights: the paired 16-byte stream halves the weight bytes, so
        # the tile optimum moves away from the FP8 ladder.  Measured per expert
        # row count (N64 / N128 / N128-MT2 sweep):
        #   L2 takes N128 from the first row - it halves the activation re-reads
        #   L1 needs about twelve rows before N128 pays
        #   both take MT2 once an expert holds two M tiles, where one converted
        #   fragment feeds both
        if grouped or not fused_l1:
            raise ValueError(
                '4-bit routed weights need the fused register path')
        sfx = '_mxfp4' if mxfp4 else '_code4'
        mx_n128 = (ntile_env != '64' and (hidden % 128) == 0
                   and (intermediate % 64) == 0 and (hidden & 31) == 0)
        if mx_n128 and dense_rows and mtile != '1':
            l1_gemm = getattr(lib, 'hcu_gemm_l1_n128_mt2' + sfx)
            l2_gemm = getattr(lib, 'hcu_gemm_l2_n128_mt2' + sfx)
        elif mx_n128 and hot_rows:
            l1_gemm = getattr(lib, 'hcu_gemm_l1_n128' + sfx)
            l2_gemm = getattr(lib, 'hcu_gemm_l2_n128' + sfx)
        elif mx_n128:
            l1_gemm = getattr(lib, 'hcu_gemm_l1_n64' + sfx)
            l2_gemm = getattr(lib, 'hcu_gemm_l2_n128' + sfx)
        else:
            l1_gemm = getattr(lib, 'hcu_gemm_l1_n64' + sfx)
            l2_gemm = getattr(lib, 'hcu_gemm_l2_n64' + sfx)

    def _wt(weights):
        return tuple(ctypes.c_void_p(t.data_ptr()) for t in weights)

    offsets_device = offsets if offsets.device.type == 'cuda' else offsets.to(device)
    gate_up = sym_buffer._native_gate_up
    if fused_l1:
        _check(lib, l1_gemm(
            ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
            *_wt(l1_weights),
            ctypes.c_void_p(offsets_device.data_ptr()),
            ctypes.c_void_p(gate_up.data_ptr()),
            local_experts, hidden, 2 * intermediate,
            float(activation_clamp), stream), 'l1 fused gemm')
    else:
        _check(lib, plain_gemm(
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
    # N64 L2 can write the down rows straight into the source rank's
    # contribution buffer, which removes the scatter kernel and the route
    # buffer round trip.  Other L2 variants keep the separate scatter.
    fused_scatter = scatter is not None
    if fused_scatter:
        if mxfp4:
            # Only fuse where the schedule already is N64.  Forcing N64 just to
            # get its scatter epilogue measured 5..7% slower end to end than
            # keeping the N128 schedule and scattering in a separate pass
            # (469.7/480.3/524.7 vs 445.5/452.0/489.1 us at 8/16/32 tokens per
            # rank, E=192), and fusing the epilogue into N128 measured neutral
            # at 2.7 rows per expert and 1% worse above that.
            fused_scatter = l2_gemm is lib.hcu_gemm_l2_n64_mxfp4
            if fused_scatter:
                l2_gemm = lib.hcu_gemm_l2_n64_mxfp4_scatter
        elif code4:
            fused_scatter = l2_gemm is lib.hcu_gemm_l2_n64_code4
            if fused_scatter:
                l2_gemm = lib.hcu_gemm_l2_n64_code4_scatter
        else:
            fused_scatter = l2_gemm is lib.hcu_gemm_l2_n64
            if fused_scatter:
                l2_gemm = lib.hcu_gemm_l2_n64_scatter
    _check(lib, l2_gemm(
        ctypes.c_void_p(act_q.data_ptr()),
        ctypes.c_void_p(act_scale.data_ptr()),
        *_wt(l2_weights),
        ctypes.c_void_p(offsets_device.data_ptr()),
        ctypes.c_void_p(down.data_ptr()),
        local_experts, intermediate, hidden, stream,
        *(scatter if fused_scatter else ())), 'l2 gemm')
    return None if fused_scatter else down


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
    rows_per_expert = rows_total // max(sym_buffer.layout.local_experts, 1)
    return _run_experts_from_fp8(
        sym_buffer, l1_weights, l2_weights, activation_clamp, offsets,
        hot_rows=rows_per_expert >= 12, dense_rows=rows_per_expert >= 20)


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


_PHASE_ENABLED = os.environ.get('GC_MOE_HCU_PHASE_TIME') == '1'
_PHASE_STAMPS = []
_PHASE_STEPS = []


def _phase(name):
    """Record a CUDA event for the stage that just finished (debug only)."""
    if not _PHASE_ENABLED:
        return
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    _PHASE_STAMPS.append((name, ev))


def _phase_dump(tokens):
    """Accumulate one step's events; print the mean per stage every 20 steps.

    Nothing is synchronised inside the step, so what the events measure is the
    GPU timeline - including any device-side wait for a peer, and including the
    idle gaps when the host cannot feed the stream fast enough.
    """
    if not _PHASE_ENABLED or len(_PHASE_STAMPS) < 2:
        return
    _PHASE_STEPS.append(list(_PHASE_STAMPS))
    _PHASE_STAMPS.clear()
    if len(_PHASE_STEPS) < 20:
        return
    torch.cuda.synchronize()
    acc = {}
    for stamps in _PHASE_STEPS:
        prev = stamps[0][1]
        for name, ev in stamps[1:]:
            acc.setdefault(name, []).append(prev.elapsed_time(ev) * 1000)
            prev = ev
    parts = ' '.join(f'{n}={sum(v) / len(v):.1f}' for n, v in acc.items())
    print(f'  [phase t={tokens}] {parts}', flush=True)
    _PHASE_STEPS.clear()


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

    # Two independent readiness signals instead of one global barrier:
    #   flag[0] = id table published (block 0 of the quantize kernel)
    #   flag[2] = activations written (the route build, enqueued after it)
    # The id exchange therefore overlaps the quantization, and the activation
    # pull waits per source only.
    state.epoch += 1
    _phase('start')
    if tokens:
        _check(lib, lib.hcu_quantize_rows_fp8_ids(
            ctypes.c_void_p(sym_buffer.x.data_ptr()),
            ctypes.c_void_p(state.x_all.data_ptr()),
            ctypes.c_void_p(state.xs_all.data_ptr()),
            tokens, hidden,
            ctypes.c_void_p(sym_buffer.topk_idx.data_ptr()),
            ctypes.c_void_p(state.ids_all.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_ids_g.data_ptr()),
            ctypes.c_void_p(state.flags.data_ptr()),
            rank, tokens, topk, state.epoch, stream), 'quantize x + publish ids')
    else:
        _check(lib, lib.hcu_publish_ids_empty(
            ctypes.c_void_p(state.flags.data_ptr()), state.epoch, stream),
            'publish empty ids')

    _phase('quant_ids')
    counts = sym_buffer._native_route_counts
    offsets = sym_buffer._native_route_offsets
    _phase('route')
    _check(lib, lib.hcu_route_build(
        ctypes.c_void_p(sym_buffer._native_ids_g.data_ptr()),
        ctypes.c_void_p(state.flags.data_ptr()),
        ctypes.c_void_p(counts.data_ptr()),
        ctypes.c_void_p(offsets.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_slot.data_ptr()),
        rank, local_experts, ranks, tokens, topk,
        ctypes.c_void_p(state.peer_ids.data_ptr()),
        ctypes.c_void_p(state.peer_flags.data_ptr()),
        tokens * topk, state.epoch, stream), 'route build')

    _phase('dispatch')
    _check(lib, lib.hcu_dispatch_rows_fp8(
        ctypes.c_void_p(state.peer_x.data_ptr()),
        ctypes.c_void_p(state.peer_xs.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
        ctypes.c_void_p(offsets.data_ptr()),
        local_experts,
        ctypes.c_void_p(sym_buffer._native_x.data_ptr()),
        ctypes.c_void_p(sym_buffer._native_x_scale.data_ptr()),
        max_routes, hidden, ctypes.c_void_p(state.peer_flags.data_ptr()),
        state.epoch, stream), 'gather rows')

    _phase('l1')
    routes = tokens * topk
    down = _run_experts_from_fp8(
        sym_buffer, l1_weights, l2_weights, activation_clamp, offsets,
        use_lds=routes >= local_experts * 4,
        use_grouped_lds=routes >= local_experts,
        sk_warps=(0 if os.environ.get('GC_MOE_HCU_SPLIT_K') == '0' else 4),
        hot_rows=(routes >= local_experts * 12),
        dense_rows=(routes >= local_experts * 20),
        scatter=(
            ctypes.c_void_p(state.peer_contrib.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_slot.data_ptr()),
            rank, capacity, topk))

    _phase('quant_mid_l2')
    if down is not None:
        _check(lib, lib.hcu_scatter_contrib(
            ctypes.c_void_p(state.peer_contrib.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_src.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_token.data_ptr()),
            ctypes.c_void_p(sym_buffer._native_route_slot.data_ptr()),
            ctypes.c_void_p(offsets.data_ptr()),
            local_experts, rank, capacity, topk, hidden, max_routes, stream),
            'scatter')
    _phase('scatter')
    _check(lib, lib.hcu_wait_done(
        ctypes.c_void_p(state.flags.data_ptr()),
        ctypes.c_void_p(state.peer_flags.data_ptr()),
        rank, ranks, state.epoch, stream), 'wait done')

    _phase('wait')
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
    _phase('combine')
    _phase_dump(tokens)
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