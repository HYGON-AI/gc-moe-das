"""HCU gfx938 MegaMoE weight packing and workspace layout helpers.

The PPU path consumes Tensor-Cell packets.  On HCU the routed weights keep
their MXFP4 (E2M1 codes + UE8M0 block scales) representation at the API
boundary.  The default native backend keeps that MXFP4 K32-block-scale format
and packs it directly for the gfx938 HIP kernels; the optional code4 layout,
the native FP8 requantization and the DeepGEMM HIPC N32 layouts are packed by
the alternate helpers in this module.
"""

import os
from dataclasses import dataclass

import torch

from .gc_moe import align
from ..impls.hcu.backend import selected_backend

LOCAL_RANKS, MAX_RANKS = 8, 64
HEADER_BYTES = 256
# DeepGEMM W4A8 MegaMoE has dedicated kernel instances for these geometries.
W4A8_GEOMETRIES = ((5120, 2304), (6144, 2048))
_MXFP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def check_weight_dimensions(hidden: int, intermediate: int) -> None:
    if not (1024 <= hidden <= 8192 and hidden % 512 == 0
            and intermediate >= 128 and intermediate % 128 == 0):
        raise ValueError(
            'expected hidden in [1024, 8192] aligned to 512 and a positive '
            'intermediate aligned to 128')
    if (hidden, intermediate) not in W4A8_GEOMETRIES:
        supported = ', '.join(f'{h}/{i}' for h, i in W4A8_GEOMETRIES)
        raise ValueError(
            f'HCU W4A8 MegaMoE supports hidden/intermediate {supported}; '
            f'got {hidden}/{intermediate}')


def check_tensor(tensor, shape, dtype, device):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
            or tensor.dtype != dtype or tensor.device != device
            or not tensor.is_contiguous()):
        raise ValueError(f'expected contiguous {dtype} {shape} on {device}')
    return tensor


@dataclass(frozen=True)
class HCUBufferView:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class HCUBufferLayout:
    """Python-visible layout mirrored from the PPU workspace contract."""

    ranks: int
    experts: int
    capacity: int
    topk: int
    hidden: int
    intermediate: int

    @property
    def local_experts(self) -> int:
        return self.experts // self.ranks

    @property
    def max_routes(self) -> int:
        return self.capacity * self.ranks * self.topk

    @property
    def header_bytes(self) -> int:
        return align((6 * max(LOCAL_RANKS, self.ranks) + 6) * 4, HEADER_BYTES)


def _mxfp4_table(device) -> torch.Tensor:
    return torch.tensor(_MXFP4_VALUES, dtype=torch.float32, device=device)


def sign_extend_u4(codes: torch.Tensor) -> torch.Tensor:
    """Map 0..15 storage codes to signed INT4 values in -8..7."""
    signed = codes.to(torch.int8)
    return torch.where(signed >= 8, signed - 16, signed)


def dequantize_mxfp4(weight: torch.Tensor, scale: torch.Tensor, *,
                     chunk_experts: int = 1) -> torch.Tensor:
    """Dequantize packed MXFP4 weights to ``[E, N, K]`` FP32.

    ``weight`` is ``[E, N, K/2]`` uint8 with the even K element in the low
    nibble and the odd K element in the high nibble.  ``scale`` is
    ``[E, N, K/32]`` UE8M0 bytes.
    """
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError('expected uint8 packed MXFP4 weights and UE8M0 scales')
    experts, n, k_half = weight.shape
    k = 2 * k_half
    if scale.shape != (experts, n, k // 32):
        raise ValueError('MXFP4 scale shape must be [E, N, K/32]')
    out = torch.empty((experts, n, k), dtype=torch.float32, device=weight.device)
    table = _mxfp4_table(weight.device)
    for start in range(0, experts, chunk_experts):
        end = min(start + chunk_experts, experts)
        w = weight[start:end]
        sf = scale[start:end]
        codes = torch.empty((end - start, n, k), dtype=torch.uint8, device=w.device)
        codes[..., 0::2] = w & 0x0F
        codes[..., 1::2] = w >> 4
        magnitudes = table[(codes & 0x07).long()]
        values = torch.where((codes & 0x08) != 0, -magnitudes, magnitudes)
        exponents = torch.exp2(sf.to(torch.float32) - 127.0)
        values *= exponents.repeat_interleave(32, dim=-1)
        out[start:end].copy_(values)
    return out


def quantize_u4_channelwise(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric signed INT4 per output channel.

    Returns storage codes ``[E, N, K]`` uint8 in 0..15 (two's complement) and
    FP32 scales ``[E, N]``.  The HCU kernel sign-extends the nibbles, so
    ``sign_extend_u4(codes) * scale`` is the dequantized value.
    """
    amax = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 7.0
    quantized = torch.round(values / scale).clamp(-8, 7).to(torch.int8)
    codes = quantized.to(torch.uint8) & 0x0F
    return codes, scale.squeeze(-1).to(torch.float32)


def _mxfp4_pair_to_u4(pair, *, chunk_experts: int = 1):
    weight, scale = pair
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError('expected (uint8 MXFP4 weight, uint8 UE8M0 scale)')
    experts, n, k_half = weight.shape
    k = 2 * k_half
    if scale.shape != (experts, n, k // 32):
        raise ValueError('MXFP4 scale shape must be [E, N, K/32]')
    codes_out = torch.empty((experts, n, k), dtype=torch.uint8, device=weight.device)
    scales_out = torch.empty((experts, n), dtype=torch.float32, device=weight.device)
    table = _mxfp4_table(weight.device)
    for start in range(0, experts, chunk_experts):
        end = min(start + chunk_experts, experts)
        w = weight[start:end]
        sf = scale[start:end]
        codes = torch.empty((end - start, n, k), dtype=torch.uint8, device=w.device)
        codes[..., 0::2] = w & 0x0F
        codes[..., 1::2] = w >> 4
        magnitudes = table[(codes & 0x07).long()]
        values = torch.where((codes & 0x08) != 0, -magnitudes, magnitudes)
        values *= torch.exp2(sf.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
        q, s = quantize_u4_channelwise(values)
        codes_out[start:end].copy_(q)
        scales_out[start:end].copy_(s)
    return codes_out, scales_out


def mxfp4_to_u4_pair(pair, *, chunk_experts: int = 1):
    """Public helper used by tests to reproduce the routed weight quantization."""
    return _mxfp4_pair_to_u4(pair, chunk_experts=chunk_experts)


def _u4_pair_to_bf16(pair, chunk=4):
    """Dequantise a ``(signed INT4 codes, per-channel scale)`` pair to BF16."""
    codes, scales = pair
    e, n, k = codes.shape
    out = torch.empty((e, n, k), dtype=torch.bfloat16, device=codes.device)
    for start in range(0, e, chunk):
        stop = min(start + chunk, e)
        out[start:stop] = (sign_extend_u4(codes[start:stop]).float()
                           * scales[start:stop].unsqueeze(-1)).to(
                               torch.bfloat16)
    return out


def mxfp4_enabled() -> bool:
    """Whether the native backend keeps the routed weights in MXFP4 form.

    MXFP4 with K32 block scales is the native default; set
    ``GC_MOE_HCU_MXFP4=0`` to fall back to the legacy per-channel path.
    """
    return os.environ.get('GC_MOE_HCU_MXFP4', '1') == '1'


def _gate_up_perm(n, gran):
    """Row permutation of the L1 gate/up interleave, applied to every per-N
    array (codes, exponents, channel scales) so they stay in step."""
    half = n // 2
    idx = torch.arange(n)
    gate = idx[:half].view(half // gran, gran)
    up = idx[half:].view(half // gran, gran)
    return torch.stack((gate, up), dim=1).reshape(n)


def _pack_mxfp4_matrix(weight, block_scale, interleave_perm=None):
    """MXFP4 ``(nibble pairs [N, K/2], UE8M0 [N, K/32])`` -> the three tensors
    the N64 kernel consumes.

    Returns ``(nibbles, block shifts, per-channel E8M0 bytes)`` in the layout the
    kernel loads: a _lane_ owns 16 contiguous nibble bytes per (N32, K64) block,
    holding two consecutive K32 blocks, and 8 contiguous shift bytes per
    (K64, N64) block.  That makes both loads the full 16 / 8 bytes wide instead
    of 8 / 1.

    The shift is ``(e - 127) - p`` where ``p`` is the smallest block exponent in
    that output channel, so every shift lands in [0, 13] - the 8192x span E5M2's
    five-bit exponent allows - and it is stored pre-multiplied by 4 (one E5M2
    exponent step) so the kernel folds it into the lookup table with a byte-wise
    add.  The channel part is exactly ``2^p``, so it ships as the same E8M0 byte
    the source uses (``p + 127``); the epilogue puts the magnitude back with one
    shift, which keeps the table add-only and the scale footprint one byte per
    output column.
    """
    n, k_half = weight.shape
    k = 2 * k_half
    codes = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
    codes[:, 0::2] = weight & 0x0F
    codes[:, 1::2] = weight >> 4

    raw = block_scale.to(torch.int16) - 127          # [N, K/32]
    pmin = raw.min(dim=-1, keepdim=True).values      # [N, 1]
    shift = raw - pmin
    if int(shift.max()) > 13:
        raise ValueError('MXFP4 block exponents of one channel span more than '
                         '8192x; the E5M2 fold needs the shift in [0, 13]')
    chan = pmin.squeeze(-1) + 127                    # [N] E8M0 exponent
    if int(chan.min()) < 1 or int(chan.max()) > 254:
        raise ValueError('MXFP4 channel exponents do not fit E8M0 '
                         '(2^-126 .. 2^127)')
    channel_scale = chan.to(torch.uint8)

    if interleave_perm is not None:
        codes = codes[interleave_perm]
        shift = shift[interleave_perm]
        channel_scale = channel_scale[interleave_perm]

    if (k // 32) & 1:
        raise ValueError('MXFP4 needs K divisible by 64')

    tiled = _tile_fp8_weight_reg(codes, n, k)        # (N/32, 2, 16, K/32, 4, 8)
    # Each 32-element block is four groups of eight; inside a group the first
    # four elements go to the low nibbles and the last four to the high nibbles
    # of the same four bytes, so the kernel can split the word with one mask
    # and one shift and needs no byte permute.
    quad = tiled.reshape(n // 32, 2, 16, k // 32, 4, 2, 4)
    packed = (quad[..., 0, :] | (quad[..., 1, :] << 4)).reshape(
        n // 32, 2, 16, k // 32, 16)
    # The nibble array is lane major: 64 lanes x 8 bytes per K32 block, exactly
    # what the kernel addresses (its old byte offset was `lane * 8`).  Pair two
    # consecutive K32 blocks per lane so one 16-byte load covers both:
    #   new[n32][ktp][lane][ktin][8] = old[n32][2*ktp+ktin][lane][8]
    lanes = packed.reshape(n // 32, k // 32, 64, 8)
    pairs = lanes.reshape(n // 32, k // 64, 2, 64, 8)
    nibbles = pairs.permute(0, 1, 3, 2, 4).reshape(
        n // 32, k // 64, 64, 16).contiguous()

    # Shifts: 8 bytes per (K64, N64, lane), ordered
    # [K32 half 0: q0, q1, q2, q3][K32 half 1: q0..q3] with q = N32*2 + N16.
    add = (shift * 4).to(torch.uint8)                # E5M2 exponent step, 0..52
    ex = add.t().contiguous().view(k // 64, 2, n // 64, 4, 16)
    ex = ex.permute(0, 2, 4, 1, 3)
    expo = ex.reshape(k // 64, n // 64, 16, 8).contiguous()
    return nibbles, expo, channel_scale.contiguous()


def code4_enabled() -> bool:
    """Whether the native backend stores the routed weights as per-channel
    4-bit codes (one scale per output channel, no per-block exponent)."""
    return os.environ.get('GC_MOE_HCU_CODE4') == '1'


def _tile_code4(nib, n, k):
    """Sign-magnitude nibbles ``[N, K]`` -> the 16-byte lane-paired stream.

    Same geometry as the MXFP4 packing: per (N32, K64) block a lane owns 16
    bytes holding two consecutive K32 slices, 4 bytes per N16 tile.
    """
    if (k // 32) & 1:
        raise ValueError('4-bit weights need K divisible by 64')
    tiled = _tile_fp8_weight_reg(nib.view(torch.uint8), n, k)
    quad = tiled.reshape(n // 32, 2, 16, k // 32, 4, 2, 4)
    packed = (quad[..., 0, :] | (quad[..., 1, :] << 4)).reshape(
        n // 32, 2, 16, k // 32, 16)
    lanes = packed.reshape(n // 32, k // 32, 64, 8)
    pairs = lanes.reshape(n // 32, k // 64, 2, 64, 8)
    return pairs.permute(0, 1, 3, 2, 4).reshape(
        n // 32, k // 64, 64, 16).contiguous()


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Candidate clip levels for the per-channel scale, expressed as amax/k.  With
# eight E2M1 code points the MSE-optimal clip sits near 2 sigma, i.e. k around
# 10..13 for Gaussian weights, not at amax (k = 6).  The scale is picked per
# output channel by minimising the actual requantisation error, which cuts the
# weight error by about 5x at zero cost in the kernel (same codebook, same
# table, one scale per channel either way).
_E2M1_CLIP_K = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 16.0)


def code4_quantize(weight):
    """Per-channel 4-bit E2M1 quantisation of ``[N, K]`` FP32 weights.

    Returns ``(nibble [N, K] uint8 sign-magnitude, scale [N] float32)`` with the
    per-channel clip scale chosen to minimise the requantisation error.
    """
    bounds = torch.tensor(_E2M1_BOUNDS, device=weight.device)
    mag_tab = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=weight.device)
    amax = weight.abs().amax(dim=-1).clamp_min(1e-10)
    best_scale = best_err = None
    for k in _E2M1_CLIP_K:
        scale = amax / k
        q = weight / scale.unsqueeze(1)
        code = torch.bucketize(q.abs(), bounds)
        deq = mag_tab[code] * torch.where(q < 0, -1.0, 1.0) * scale.unsqueeze(1)
        err = ((weight - deq) ** 2).sum(dim=-1)
        if best_err is None:
            best_scale, best_err = scale, err
            best_code, best_sign = code, (q < 0)
        else:
            m = err < best_err
            best_scale = torch.where(m, scale, best_scale)
            best_err = torch.where(m, err, best_err)
            best_code = torch.where(m.unsqueeze(1), code, best_code)
            best_sign = torch.where(m.unsqueeze(1), q < 0, best_sign)
    nib = (best_code.to(torch.uint8) | (best_sign.to(torch.uint8) << 3))
    return nib, best_scale.contiguous()


def _pack_code4_matrix(codes, scale, interleave_perm=None):
    """``(E2M1 code [N, K/2], UE8M0 [N, K/32])`` source pair -> one expert's
    per-channel 4-bit codes and scale."""
    weight = dequantize_mxfp4(codes.unsqueeze(0), scale.unsqueeze(0))[0]
    nib, ch = code4_quantize(weight)
    if interleave_perm is not None:
        nib = nib[interleave_perm]
        ch = ch[interleave_perm]
    return _tile_code4(nib, nib.shape[0], nib.shape[1]), ch.contiguous()


def pack_hcu_code4_weights(l1_pair, l2_pair):
    """Pack per-channel 4-bit E2M1 codes for the native kernels.

    ``l1_pair``/``l2_pair`` are the API-level MXFP4 pairs ``(nibbles
    [E, N, K/2], UE8M0 [E, N, K/32])``; the block scales are replaced by one
    scale per output channel, which is what lets the kernel use a constant
    lookup table (no per-block shift) and no exponent stream.
    """
    experts = l1_pair[0].shape[0]
    rows = l1_pair[0].shape[1]
    hidden = l1_pair[0].shape[-1] * 2
    intermediate = l2_pair[0].shape[-1] * 2
    dev = l1_pair[0].device
    # The fused epilogue pairs a 16-column tile's low eight columns (gate)
    # with its high eight (up), so the interleave is always eight rows wide.
    perm = _gate_up_perm(rows, 8).to(dev)
    w1 = torch.empty((experts, rows // 32, hidden // 64, 64, 16),
                     dtype=torch.uint8, device=dev)
    w1_s = torch.empty((experts, rows), dtype=torch.float32, device=dev)
    w2 = torch.empty((experts, hidden // 32, intermediate // 64, 64, 16),
                     dtype=torch.uint8, device=dev)
    w2_s = torch.empty((experts, hidden), dtype=torch.float32, device=dev)
    for e in range(experts):
        nib, ch = _pack_code4_matrix(l1_pair[0][e], l1_pair[1][e], perm)
        w1[e].copy_(nib)
        w1_s[e].copy_(ch)
        nib, ch = _pack_code4_matrix(l2_pair[0][e], l2_pair[1][e])
        w2[e].copy_(nib)
        w2_s[e].copy_(ch)
    return ((w1.view(experts, rows, hidden // 2), w1_s),
            (w2.view(experts, hidden, intermediate // 2), w2_s))


def pack_hcu_weights_from_mxfp4(l1_pair, l2_pair):
    """Pack the routed weights for the MXFP4 native path.

    ``l1_pair``/``l2_pair`` are the API-level ``(uint8 packed nibbles
    [E, N, K/2], uint8 UE8M0 [E, N, K/32])`` MXFP4 pairs, so the weights keep
    the block scales the source produced instead of being requantised to FP8.
    """
    experts = l1_pair[0].shape[0]
    intermediate = l2_pair[0].shape[-1] * 2   # stored nibbles are K/2
    rows = l1_pair[0].shape[1]
    hidden = l1_pair[0].shape[-1] * 2
    # Always eight rows: see the code4 packer.
    perm = _gate_up_perm(rows, 8)
    perm = perm.to(l1_pair[0].device)

    w1 = torch.empty((experts, rows // 32, hidden // 64, 64, 16),
                     dtype=torch.uint8, device=l1_pair[0].device)
    w1_s = torch.empty((experts, rows), dtype=torch.uint8,
                       device=l1_pair[0].device)
    w1_x = torch.empty((experts, hidden // 64, rows // 64, 16, 8),
                       dtype=torch.uint8, device=l1_pair[0].device)
    w2 = torch.empty((experts, hidden // 32, intermediate // 64, 64, 16),
                     dtype=torch.uint8, device=l2_pair[0].device)
    w2_s = torch.empty((experts, hidden), dtype=torch.uint8,
                       device=l2_pair[0].device)
    w2_x = torch.empty((experts, intermediate // 64, hidden // 64, 16, 8),
                       dtype=torch.uint8, device=l2_pair[0].device)
    for e in range(experts):
        nib, sh, sc = _pack_mxfp4_matrix(l1_pair[0][e], l1_pair[1][e], perm)
        w1[e].copy_(nib)
        w1_x[e].copy_(sh)
        w1_s[e].copy_(sc)
        nib, sh, sc = _pack_mxfp4_matrix(l2_pair[0][e], l2_pair[1][e])
        w2[e].copy_(nib)
        w2_x[e].copy_(sh)
        w2_s[e].copy_(sc)
    return ((w1.view(experts, rows, hidden // 2), w1_x, w1_s),
            (w2.view(experts, hidden, intermediate // 2), w2_x, w2_s))


def pack_hcu_weights_from_u4(l1_pair, l2_pair, capacity=None):
    """Pack signed INT4 ``[E, N, K]`` codes and FP32 channel scales.

    DeepGEMM uses HIPC N32; the native FP8 path requantizes to per-channel
    E4M3 weights for the FP8 MMA kernels.
    """
    if selected_backend() == 'deepgemm':
        from ..impls.hcu import mega
        if mega.weight_mode() == 'w8a8':
            # DeepGEMM's FP8 path quantises plain weights itself, so hand it
            # the dequantised MXFP4 source: the weights then land on the same
            # per-channel FP8 grid the native backend uses.
            return mega.transform_weights(_u4_pair_to_bf16(l1_pair),
                                          _u4_pair_to_bf16(l2_pair),
                                          capacity=capacity)
        return mega.transform_weights(l1_pair, l2_pair)
    return pack_fp8_weights_from_u4(l1_pair, l2_pair)


def _tile_fp8_weight(code, rows, k):
    """Reorder an FP8 ``[rows, k]`` matrix into 16x32 K-major tiles."""
    if rows % 16 or k % 32:
        raise ValueError('native FP8 weights need rows % 16 == 0 and k % 32 == 0')
    return code.view(rows // 16, 16, k // 32, 32).permute(0, 2, 1, 3)


def _tile_fp8_weight_reg(code, rows, k):
    """Pack an FP8 ``[rows, k]`` matrix for register-direct MMA.

    Each (N32, K32) block is stored as 64 lanes x (2 x 8B).  Lane ``l`` holds
    ``rows`` fragment rows ``l & 15`` and K offset ``(l >> 4) * 8`` for both
    N16 tiles, so one 16-byte load per lane feeds two ``du_mma`` calls without
    an LDS round trip.
    """
    if rows % 32 or k % 32:
        raise ValueError(
            'register-direct FP8 weights need rows % 32 == 0 and k % 32 == 0')
    return code.view(torch.uint8).view(
        rows // 32, 2, 16, k // 32, 4, 8).permute(0, 3, 4, 2, 1, 5)


FP8_GROUP_K = 128


def quantize_fp8_grouped(weight, group=FP8_GROUP_K):
    """Quantize ``[E, N, K]`` weights to FP8 with FP32 K-group scales.

    Returns ``(fp8 [E, N, K], scale [E, K/group, N])``.  The scale layout is
    group-major so a GEMM block can read the 32 scales of its N tile
    contiguously.
    """
    experts, rows, k = weight.shape
    if group <= 0 or k % group:
        raise ValueError('K must be divisible by the FP8 group size')
    values = weight.float().view(experts, rows, k // group, group)
    scale = values.abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    codes = (values / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(
        torch.float8_e4m3fn).view(experts, rows, k).contiguous()
    return codes, scale.permute(0, 2, 1).contiguous()


def tile_fp8_weights(weight):
    """Permute FP8 ``[E, N, K]`` into the native 16x32 K-major tile order."""
    experts, rows, k = weight.shape
    if rows % 16 or k % 32:
        raise ValueError('native FP8 weights need N % 16 == 0 and K % 32 == 0')
    codes = weight.view(torch.uint8)
    return codes.view(experts, rows // 16, 16, k // 32, 32).permute(
        0, 1, 3, 2, 4).contiguous().view(
            experts, rows, k).view(torch.float8_e4m3fn)


def tile_fp8_weights_reg(weight):
    """Permute FP8 ``[E, N, K]`` into the register-direct MMA layout."""
    experts, rows, k = weight.shape
    if rows % 32 or k % 32:
        raise ValueError(
            'register-direct FP8 weights need N % 32 == 0 and K % 32 == 0')
    codes = weight.view(torch.uint8)
    return codes.view(experts, rows // 32, 2, 16, k // 32, 4, 8).permute(
        0, 1, 4, 5, 3, 2, 6).contiguous().view(
            experts, rows // 32, k // 32, 64, 2, 8)


def untilt_fp8_weight(tiled, rows, k):
    """Inverse of :func:`tile_fp8_weights` for one expert."""
    codes = tiled.view(torch.uint8).view(rows // 16, k // 32, 16, 32).permute(
        0, 2, 1, 3).reshape(rows, k)
    return codes.view(torch.float8_e4m3fn)


def _interleave_gate_up_l1_8(code, scale, intermediate):
    """Order L1 rows as gate8/up8 pairs for the register-direct epilogue.

    Each N16 accumulator then contains 8 gate columns followed by the 8
    matching up columns; the SwiGLU epilogue pairs c with c+8 inside the
    same 16-column tile instead of pairing two different N16 tiles.
    """
    k = code.shape[-1]
    gate = code[:intermediate].view(intermediate // 8, 8, k)
    up = code[intermediate:].view(intermediate // 8, 8, k)
    code = torch.stack((gate, up), dim=1).reshape(2 * intermediate, k)
    gate_s = scale[:intermediate].view(intermediate // 8, 8)
    up_s = scale[intermediate:].view(intermediate // 8, 8)
    scale = torch.stack((gate_s, up_s), dim=1).reshape(2 * intermediate)
    return code, scale


def _interleave_gate_up_l1(code, scale, intermediate):
    """Order L1 rows as gate16/up16 pairs for the fused SwiGLU epilogue."""
    k = code.shape[-1]
    gate = code[:intermediate].view(intermediate // 16, 16, k)
    up = code[intermediate:].view(intermediate // 16, 16, k)
    code = torch.stack((gate, up), dim=1).reshape(2 * intermediate, k)
    gate_s = scale[:intermediate].view(intermediate // 16, 16)
    up_s = scale[intermediate:].view(intermediate // 16, 16)
    scale = torch.stack((gate_s, up_s), dim=1).reshape(2 * intermediate)
    return code, scale


def pack_fp8_weights_from_u4(l1_pair, l2_pair):
    """Requantize INT4 expert weights to tiled E4M3.

    Each ``16x32`` FP8 tile is contiguous so a GEMM block streams its B
    operand with fully coalesced 512-byte tile loads instead of 32-byte
    segments strided by ``K``.
    """
    codes1, scales1 = l1_pair
    codes2, scales2 = l2_pair
    experts, rows, hidden = codes1.shape
    intermediate = codes2.shape[-1]
    if rows != 2 * intermediate or codes2.shape[-2] != hidden:
        raise ValueError('invalid routed weight shapes for the FP8 native backend')
    device = codes1.device
    # Register-direct packing is the native per-channel default: every N32/K32
    # tile keeps the two N16 B fragments adjacent, so one 16 B lane load feeds
    # both du_mma calls.
    reg_layout = os.environ.get('GC_MOE_HCU_REG_LAYOUT', '1') != '0'
    if reg_layout:
        w1_codes = torch.empty(
            (experts, rows // 32, hidden // 32, 4, 16, 2, 8),
            dtype=torch.uint8, device=device)
        w2_codes = torch.empty(
            (experts, hidden // 32, intermediate // 32, 4, 16, 2, 8),
            dtype=torch.uint8, device=device)
    else:
        w1_codes = torch.empty(
            (experts, rows // 16, hidden // 32, 16, 32),
            dtype=torch.uint8, device=device)
        w2_codes = torch.empty(
            (experts, hidden // 16, intermediate // 32, 16, 32),
            dtype=torch.uint8, device=device)
    w1_scales = torch.empty((experts, rows), dtype=torch.float32, device=device)
    w2_scales = torch.empty((experts, hidden), dtype=torch.float32, device=device)
    for expert in range(experts):
        gate_up = sign_extend_u4(codes1[expert]).float() * scales1[expert].unsqueeze(1)
        scale1 = gate_up.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0
        code1 = (gate_up / scale1).clamp(-448.0, 448.0).to(
            torch.float8_e4m3fn).view(torch.uint8)
        scale1_flat = scale1.squeeze(1)
        if experts >= 8:
            if reg_layout:
                code1, scale1_flat = _interleave_gate_up_l1_8(
                    code1, scale1_flat, intermediate)
            else:
                code1, scale1_flat = _interleave_gate_up_l1(
                    code1, scale1_flat, intermediate)
        if reg_layout:
            w1_codes[expert].copy_(_tile_fp8_weight_reg(code1, rows, hidden))
        else:
            w1_codes[expert].copy_(_tile_fp8_weight(code1, rows, hidden))
        w1_scales[expert].copy_(scale1_flat)
        down = sign_extend_u4(codes2[expert]).float() * scales2[expert].unsqueeze(1)
        scale2 = down.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0
        code2 = (down / scale2).clamp(-448.0, 448.0).to(
            torch.float8_e4m3fn).view(torch.uint8)
        if reg_layout:
            w2_codes[expert].copy_(
                _tile_fp8_weight_reg(code2, hidden, intermediate))
        else:
            w2_codes[expert].copy_(_tile_fp8_weight(code2, hidden, intermediate))
        w2_scales[expert].copy_(scale2.squeeze(1))
    return ((w1_codes.view(experts, rows, hidden), w1_scales),
            (w2_codes.view(experts, hidden, intermediate), w2_scales))


def transform_weights_for_gc_moe_hcu(l1_weights, l2_weights, activation='swiglu',
                                     *, routed_precision=None, routed_fp8=None):
    """Pack routed MXFP4 weights for the selected HCU engine.

    The routed contract intentionally matches
    :func:`gc_moe.layout.ppu_gc_moe.transform_weights_for_gc_moe_ppu`: each
    input is ``(packed_mxfp4_uint8[E, N, K/2], ue8m0_uint8[E, N, K/32])``.
    For the default native backend this keeps the checkpoint's K32 block
    scales in the native MXFP4 layout; ``GC_MOE_HCU_CODE4=1`` selects the
    optional per-channel code4 layout and ``GC_MOE_HCU_MXFP4=0`` falls back to
    the legacy u4/FP8 packing.  For the DeepGEMM backend it produces the W4A8
    HIPC N32 (or W8A8, when ``GC_MOE_HCU_DG_MODE=w8a8``) layout.  FP8
    shared-expert weights are returned unchanged; the HCU shared expert
    dequantizes them once on the host side.
    """
    if activation != 'swiglu':
        raise ValueError('only SwiGLU is supported')
    if routed_precision is None:
        routed_precision = 'fp8_fp4' if routed_fp8 else None
    if routed_precision not in (None, 'fp4_fp4', 'fp8_fp4'):
        raise ValueError('routed_precision must be fp4_fp4 or fp8_fp4')
    if routed_fp8 is not None and routed_precision is not None:
        if (routed_precision == 'fp8_fp4') != routed_fp8:
            raise ValueError('conflicting routed precision settings')
    for pair in (l1_weights, l2_weights):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(not isinstance(tensor, torch.Tensor) for tensor in pair)):
            raise ValueError('expected weight and scale tensor pairs')

    w1, w2 = l1_weights[0], l2_weights[0]
    if w1.dtype == torch.uint8 and l1_weights[1].dtype == torch.uint8:
        if w2.dtype != torch.uint8 or l2_weights[1].dtype != torch.uint8:
            raise ValueError('mixed routed weight layouts are not supported')
        hidden = w2.shape[-2]
        intermediate = w2.shape[-1] * 2
        if (w1.ndim != 3 or w1.shape[-2] != 2 * intermediate
                or w1.shape[-1] * 2 != hidden
                or w1.shape[0] != w2.shape[0] or w2.shape[0] == 0):
            raise ValueError('invalid routed MXFP4 weight shapes')
        check_weight_dimensions(hidden, intermediate)
        if selected_backend() == 'native':
            if code4_enabled():
                return pack_hcu_code4_weights(l1_weights, l2_weights)
            if mxfp4_enabled():
                return pack_hcu_weights_from_mxfp4(l1_weights, l2_weights)
        q1, s1 = _mxfp4_pair_to_u4(l1_weights)
        q2, s2 = _mxfp4_pair_to_u4(l2_weights)
        return pack_hcu_weights_from_u4((q1, s1), (q2, s2))

    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise ValueError(
            'HCU routed weights must be packed MXFP4 uint8 pairs; FP8 pairs '
            'are treated as shared-expert weights')
    # Shared-expert weights stay in their original (E4M3, FP32 scale) form.
    return (l1_weights, l2_weights)