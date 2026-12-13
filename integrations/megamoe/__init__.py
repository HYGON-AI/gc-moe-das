"""gc-moe as SGLang's standalone HCU MoE runtime (`megamoe`).

SGLang already has a runtime slot for a standalone HCU MoE package: with
`SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe` it does `import megamoe` and calls
exactly three things (sglang/srt/layers/moe/mega_moe.py):

    cast_to_fp8_channelwise(x)                  -> (fp8, per-token scale)
    get_symm_buffer_for_mega_moe(group, ...)    -> buffer with .x, .x_sf,
                                                    .topk_idx, .topk_weights
    fp8_w8a8_mega_moe(y, l1, l2, buf, ...)      -> routed decode in place

`l1`/`l2` arrive as `(w13_weight, w13_weight_scale)` / `(w2_weight, w2_scale)`:
E4M3 weights with one FP32 scale per output channel, which is also gc-moe's
native FP8 contract.  This module keeps that plumbing untouched, converts the
weights once to gc-moe's per-channel 4-bit codes (E2M1 nibbles, the
`GC_MOE_HCU_CODE4` layout) and runs the native kernels, so the routed experts
run 4-bit while SGLang needs *no* source changes - only environment:

    SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe
    MEGAMOE_HCU_BACKEND=normal          # keep the plain decode path
    PYTHONPATH=<gc-moe tree>/integrations:$PYTHONPATH

The 4-bit weights also halve the routed footprint (718 GiB of FP8 shards
become ~360 GiB), which is what lets the checkpoint fit on an 8x96 GiB node.
"""

import torch

import gc_moe
from gc_moe.layout.hcu_gc_moe import _gate_up_perm, _tile_code4, code4_quantize

__all__ = ['cast_to_fp8_channelwise', 'get_symm_buffer_for_mega_moe',
           'fp8_w8a8_mega_moe']

_WEIGHT_CACHE = {}


# --------------------------------------------------------------------------- #
# activations
# --------------------------------------------------------------------------- #
def cast_to_fp8_channelwise(x):
    """Per-token FP8 quantisation, the activation format the decode expects."""
    x = x.contiguous()
    amax = x.abs().amax(dim=-1).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (x.float() / scale.unsqueeze(1)).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn), scale


# --------------------------------------------------------------------------- #
# buffer
# --------------------------------------------------------------------------- #
class _MegaBuffer:
    """SGLang's view of a gc-moe workspace.

    SGLang stages FP8 activations into ``x``/``x_sf`` and the routing into
    ``topk_idx``/``topk_weights``; the rest is gc-moe's own workspace.
    """

    def __init__(self, sym, *, mma_type='fp8',
                 cuda_graph_max_tokens_per_rank=None):
        self._sym = sym
        self.group = sym.group
        self.num_experts = sym.num_experts
        self.num_topk = sym.num_topk
        self.hidden = sym.hidden
        self.intermediate_hidden = sym.intermediate_hidden
        self.num_max_tokens_per_rank = sym.num_max_tokens_per_rank
        self.mma_type = mma_type
        self.cuda_graph_max_tokens_per_rank = cuda_graph_max_tokens_per_rank
        self.x = torch.empty((self.num_max_tokens_per_rank, self.hidden),
                             dtype=torch.float8_e4m3fn, device=sym.device)
        self.x_sf = torch.empty((self.num_max_tokens_per_rank,),
                                dtype=torch.float32, device=sym.device)

    @property
    def topk_idx(self):
        return self._sym.topk_idx

    @property
    def topk_weights(self):
        return self._sym.topk_weights

    @property
    def sym(self):
        return self._sym


def get_symm_buffer_for_mega_moe(group, num_experts, num_max_tokens_per_rank,
                                 num_topk, hidden, intermediate_hidden,
                                 num_shared_experts=0, *, mma_type='fp8',
                                 runtime=None,
                                 cuda_graph_max_tokens_per_rank=None,
                                 quant_mode='fp8'):
    sym = gc_moe.get_symm_buffer_for_gc_moe_hcu(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden,
        intermediate_hidden, num_shared_experts=int(num_shared_experts),
        routed_precision='fp8_fp4')
    return _MegaBuffer(sym, mma_type=mma_type,
                       cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank)


# --------------------------------------------------------------------------- #
# weights: E4M3 + per-channel scale -> gc-moe 4-bit codes
# --------------------------------------------------------------------------- #
def _fp8_pair_to_code4(weight, scale, interleave_perm=None):
    """[E, N, K] E4M3 with [E, N] FP32 scale -> tiled nibbles + channel scale."""
    experts, n, k = weight.shape
    if (k & 63) or (n & 31):
        raise ValueError('gc-moe 4-bit weights need N % 32 == 0 and K % 64 == 0')
    nib = torch.empty((experts, n // 32, k // 64, 64, 16), dtype=torch.uint8,
                      device=weight.device)
    chan = torch.empty((experts, n), dtype=torch.float32, device=weight.device)
    for e in range(experts):
        deq = weight[e].float() * scale[e].float().unsqueeze(1)
        codes, ch = code4_quantize(deq)
        if interleave_perm is not None:
            codes = codes[interleave_perm]
            ch = ch[interleave_perm]
        nib[e].copy_(_tile_code4(codes, n, k))
        chan[e].copy_(ch)
    return nib.view(experts, n, k // 2), chan


def _pair_code4(pair, interleave_perm=None):
    key = (id(pair[0]), pair[0].data_ptr(),
           getattr(pair[0], '_version', 0), id(pair[1]),
           pair[1].data_ptr())
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None:
        return hit
    packed = _fp8_pair_to_code4(pair[0], pair[1], interleave_perm)
    _WEIGHT_CACHE[key] = packed
    return packed


def _routed_weights(l1, l2):
    rows = l1[0].shape[1]
    perm = _gate_up_perm(rows, 8 if l1[0].shape[0] >= 8 else 16)
    return (_pair_code4(l1, perm.to(l1[0].device)), _pair_code4(l2))


# --------------------------------------------------------------------------- #
# launch
# --------------------------------------------------------------------------- #
def fp8_w8a8_mega_moe(y, l1_weights, l2_weights, buf, *,
                      cumulative_local_expert_recv_stats=None,
                      activation_clamp=None, fast_math=True,
                      megamoe_backend=None, capacity_num_tokens=None,
                      graph=False):
    """Routed decode of `buf` into `y` (see the module docstring)."""
    sym = buf.sym
    tokens = int(min(y.shape[0], buf.x.shape[0]))
    # SGLang hands us quantised activations; gc-moe quantises after the expert
    # gather, so dequantise back to bf16 first (FP8 -> bf16 is exact, and this
    # is one token row per sequence).
    if tokens:
        sym.x[:tokens].copy_(buf.x[:tokens].float() *
                            buf.x_sf[:tokens].unsqueeze(1))
        sym.topk_idx[:tokens].copy_(buf.topk_idx[:tokens].to(sym.topk_idx.dtype))
        sym.topk_weights[:tokens].copy_(
            buf.topk_weights[:tokens].to(sym.topk_weights.dtype))

    l1, l2 = _routed_weights(l1_weights, l2_weights)
    gc_moe.hcu_fp8_fp4_gc_moe(
        y, l1, l2, sym,
        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        num_tokens_bound=capacity_num_tokens or buf.num_max_tokens_per_rank)
