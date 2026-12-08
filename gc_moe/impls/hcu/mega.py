"""HCU gfx938 MegaMoE engine bindings.

The actual device kernels live in the gfx938 DeepGEMM wheel
(``deepgemm.mega``).  Keeping the import lazy lets a CUDA/PPU checkout import
``gc_moe`` without the HCU dependency, and gives a clear error when the
installed DeepGEMM predates the W4A8 entry points.
"""

import inspect


def require_mega():
    try:
        from deepgemm.mega import (
            SymmBuffer,
            fp8_mega_moe,
            mega_moe_preprocess,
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
    return SymmBuffer, transform_weights_for_mega_moe, mega_moe_preprocess, fp8_mega_moe


def create_buffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                  hidden, intermediate_hidden):
    SymmBuffer, *_ = require_mega()
    return SymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                      hidden, intermediate_hidden, mode='w4a8')


def transform_weights(l1_weights, l2_weights):
    _, transform, _, _ = require_mega()
    return transform(l1_weights, l2_weights, mode='w4a8')


def preprocess(buffer, x, topk_idx, topk_weights, tokens):
    _, _, preprocess, _ = require_mega()
    preprocess(x, topk_idx, topk_weights, buffer, tokens, mode='w4a8')


def launch(y, l1_weights, l2_weights, buffer, activation_clamp):
    _, _, _, launch = require_mega()
    launch(y, l1_weights, l2_weights, buffer,
           activation_clamp=activation_clamp, mode='w4a8')