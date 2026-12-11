"""HCU gfx938 MegaMoE engine bindings.

The actual device kernels live in the gfx938 DeepGEMM wheel
(``deepgemm.mega``).  Keeping the import lazy lets a CUDA/PPU checkout import
``gc_moe`` without the HCU dependency, and gives a clear error when the
installed DeepGEMM predates the W4A8 entry points.
"""

import inspect
import os

import torch

# DeepGEMM quantisation modes: w4a8 = signed INT4 weights + INT8 activations
# (matches the reference GEMMs), w8a8 = per-channel FP8 E4M3 weights + FP8
# activations (the vendor default, and the same grid the native backend uses).
_DG_MODES = ('w4a8', 'w8a8')


def weight_mode() -> str:
    """Which DeepGEMM quantisation to use, from GC_MOE_HCU_DG_MODE."""
    mode = os.environ.get('GC_MOE_HCU_DG_MODE', 'w4a8')
    if mode not in _DG_MODES:
        raise ValueError(
            f'GC_MOE_HCU_DG_MODE must be one of {_DG_MODES}, got {mode!r}')
    return mode


def require_mega():
    try:
        from deepgemm.mega import (
            SymmBuffer,
            fp8_mega_moe,
            mega_moe_preprocess,
            set_megamoe_w8a8_decode_opt_max_tokens,
            transform_weights_for_mega_moe,
        )
    except ImportError as exc:
        raise RuntimeError(
            'HCU GC MoE requires the gfx938 DeepGEMM build that ships '
            'deepgemm.mega; install the DeepGEMM wheel built from the HCU '
            'gfx938 source tree') from exc
    if 'mode' not in inspect.signature(SymmBuffer).parameters:
        raise RuntimeError(
            'the installed deepgemm.mega predates W4A8 support; install the '
            'gfx938 DeepGEMM wheel whose SymmBuffer accepts mode="w4a8"')
    return (SymmBuffer, transform_weights_for_mega_moe, mega_moe_preprocess,
            fp8_mega_moe, set_megamoe_w8a8_decode_opt_max_tokens)


def create_buffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                  hidden, intermediate_hidden):
    SymmBuffer, *_ = require_mega()
    return SymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                      hidden, intermediate_hidden, mode=weight_mode())


def quantize_fp8_channelwise(weight):
    """Per output channel FP8 E4M3 quantisation, as DeepGEMM's FP8 path does.

    Returns ``(codes [E, N, K] float8_e4m3fn, scale [E, N] fp32)`` with the
    gate/up halves still separated: ``transform_weights_for_mega_moe`` applies
    its own interleave, so pre-interleaving here would corrupt the layout.
    """
    scale = (weight.abs().float().amax(dim=-1).clamp(min=1.0e-4) / 448.0)
    scale = scale.contiguous()
    codes = (weight.float() / scale.unsqueeze(-1)).to(
        torch.float8_e4m3fn).contiguous()
    return codes, scale


def transform_weights(l1_weights, l2_weights, capacity=None):
    """Pack routed weights for the selected DeepGEMM quantisation mode.

    w8a8 consumes already quantised one-byte weights, so the per-channel FP8
    quantisation happens here; w4a8 takes the signed INT4 pair straight from
    the caller.  ``capacity`` has to be published before packing when the
    caller packs before creating its SymmBuffer, otherwise the weight layout
    and the buffer can disagree about the decode packing.
    """
    _, transform, _, _, set_capacity = require_mega()
    if weight_mode() == 'w8a8':
        if capacity:
            set_capacity(int(capacity))
        l1, l1_sf = quantize_fp8_channelwise(l1_weights)
        l2, l2_sf = quantize_fp8_channelwise(l2_weights)
        return transform((l1, l1_sf), (l2, l2_sf), mode='w8a8')
    return transform(l1_weights, l2_weights, mode='w4a8')


def preprocess(buffer, x, topk_idx, topk_weights, tokens):
    _, _, preprocess, _, _ = require_mega()
    preprocess(x, topk_idx, topk_weights, buffer, tokens, mode=weight_mode())


def launch(y, l1_weights, l2_weights, buffer, activation_clamp):
    _, _, _, launch, _ = require_mega()
    launch(y, l1_weights, l2_weights, buffer,
           activation_clamp=activation_clamp, mode=weight_mode())
