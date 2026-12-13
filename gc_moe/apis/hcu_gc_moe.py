"""Validate caller tensors and launch HCU gfx938 MegaMoE decode."""

from dataclasses import dataclass
from math import inf
from operator import index

import torch
import torch.distributed as dist

from ..impls.hcu import mega
from ..layout.hcu_gc_moe import check_tensor
from ..runtime.hcu_gc_moe import HCUGCSymmBuffer


WeightPair = tuple[torch.Tensor, torch.Tensor]
SharedWeights = tuple[WeightPair, WeightPair]


@dataclass(frozen=True)
class HCUValidatedCall:
    tokens: int
    bound: int
    clamp: float
    backend: str
    routed_l1: WeightPair
    routed_l2: WeightPair
    shared: SharedWeights | None


def get_symm_buffer_for_gc_moe_hcu(*args, **kwargs):
    """Allocate an HCU GC MoE workspace for the supplied geometry."""
    return HCUGCSymmBuffer(*args, **kwargs)


def _routed_weight(pair, experts, n, k, device, backend):
    if (not isinstance(pair, (tuple, list)) or len(pair) not in (2, 3)
            or any(not isinstance(tensor, torch.Tensor) for tensor in pair)):
        raise ValueError('expected (packed weight, scale) or '
                         '(nibbles, exponent shifts, scale)')
    if len(pair) == 3:
        # MXFP4 native layout: nibble stream, per-K32 exponent shifts and one
        # per-channel E8M0 byte (the power-of-two scale 2^(byte - 127)).
        nibbles, expo, scale = pair
        if backend != 'native':
            raise ValueError('MXFP4 routed weights need the native backend')
        if nibbles.dtype != torch.uint8 or expo.dtype != torch.uint8:
            raise ValueError('MXFP4 weights need uint8 nibbles and exponents')
        if nibbles.numel() != experts * n * k // 2:
            raise ValueError(f'MXFP4 nibble stream holds {nibbles.numel()} '
                             f'bytes, expected {experts * n * k // 2}')
        # The per-channel part is exactly 2^p, shipped as one E8M0 byte.
        check_tensor(scale, (experts, n), torch.uint8, device)
        return nibbles, expo, scale
    packed, scale = pair
    if backend == 'native':
        if packed.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise ValueError('native routed weights need byte weights')
        if packed.dtype == torch.uint8 and packed.numel() == experts * n * k // 2:
            # Per-channel 4-bit codes: one nibble per element, the channel scale
            # in `scale` below.
            pass
        else:
            check_tensor(packed, (experts, n, k), packed.dtype, device)
    else:
        # DeepGEMM owns the byte layout: W4A8 packs two nibbles per byte
        # ([E, N, K/2]) while the FP8 (W8A8) pack keeps one byte per element in
        # a 7-D pair32 tensor, so check the dtype class and the element count
        # instead of the exact shape.
        if packed.dtype not in (torch.int8, torch.uint8,
                                torch.float8_e4m3fn):
            raise ValueError(
                'DeepGEMM routed weights need one-byte packed weights')
        if packed.numel() not in (experts * n * k // 2, experts * n * k):
            raise ValueError(
                f'DeepGEMM routed weight holds {packed.numel()} bytes, '
                f'expected {experts * n * k // 2} (W4A8) or '
                f'{experts * n * k} (W8A8)')
        if packed.device != device:
            raise ValueError(f'weight must be on {device}, got {packed.device}')
    if scale.ndim == 2:
        check_tensor(scale, (experts, n), torch.float32, device)
    elif scale.ndim == 3:
        if k % 128:
            raise ValueError('grouped FP8 scales need K divisible by 128')
        check_tensor(scale, (experts, k // 128, n), torch.float32, device)
    else:
        raise ValueError('expected per-channel or grouped FP32 routed scales')
    return packed, scale


def _shared_weight(pair, n, k, device):
    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(not isinstance(tensor, torch.Tensor) for tensor in pair)):
        raise ValueError('expected (E4M3 weight, FP32 per-channel scale) pairs')
    weight, scale = pair
    check_tensor(weight, (n, k), torch.float8_e4m3fn, device)
    if scale.shape not in ((n,), (n, 1)):
        raise ValueError(f'expected FP32 scale [{n}] or [{n}, 1]')
    scale = scale.contiguous().reshape(n, 1)
    check_tensor(scale, (n, 1), torch.float32, device)
    return weight, scale


def validate_call(y, l1_weights, l2_weights, sym_buffer, stats, recipe, activation,
                  activation_clamp, num_tokens_bound, shared_l1_weights,
                  shared_l2_weights, shared_recipe, *, routed_precision) -> HCUValidatedCall:
    if not isinstance(sym_buffer, HCUGCSymmBuffer):
        raise ValueError('expected a live HCU workspace')
    if sym_buffer.backend == 'deepgemm' and sym_buffer._mega is None:
        raise ValueError('expected a live HCU workspace')
    if sym_buffer.backend == 'native' and sym_buffer._native_lib is None:
        raise ValueError('expected a live HCU workspace')
    if sym_buffer.routed_precision != routed_precision:
        raise ValueError('workspace routed precision differs from the requested operator')

    device = sym_buffer._device
    if (recipe is not None and tuple(recipe) not in ((1, 1, 32), (1, 1, 128))) \
            or activation != 'swiglu':
        raise ValueError('HCU GC MoE supports MXFP4 K32 or grouped FP8 K128 '
                         'routed weights and SwiGLU only')
    if torch.cuda.current_device() != device.index:
        raise ValueError('current device differs from the workspace device')
    clamp = inf if activation_clamp is None else float(activation_clamp)
    if not clamp >= 0:
        raise ValueError('expected a nonnegative activation clamp')

    if not isinstance(y, torch.Tensor) or y.ndim != 2:
        raise ValueError('y must be a contiguous BF16 [tokens, hidden] tensor')
    tokens = y.size(0)
    capacity = sym_buffer.num_max_tokens_per_rank
    bound = capacity if num_tokens_bound is None else index(num_tokens_bound)
    if not 0 <= tokens <= bound <= capacity:
        raise ValueError('invalid token count or bound')

    hidden, intermediate = sym_buffer.hidden, sym_buffer.intermediate_hidden
    experts = sym_buffer.layout.local_experts
    backend = sym_buffer.backend
    check_tensor(y, (tokens, hidden), torch.bfloat16, device)
    if stats is not None:
        check_tensor(stats, (experts,), torch.int32, device)
    routed_l1 = _routed_weight(l1_weights, experts, 2 * intermediate, hidden, device, backend)
    routed_l2 = _routed_weight(l2_weights, experts, hidden, intermediate, device, backend)

    shared = shared_l1_weights is not None
    if shared != (shared_l2_weights is not None) or (shared and sym_buffer.shared_x is None):
        raise ValueError('supply both shared weight pairs and a shared-expert workspace')
    shared_weights = None
    if shared:
        if shared_recipe is not None and tuple(shared_recipe) not in ((1, 128, 128), (1, 1, 32)):
            raise ValueError('unsupported shared-expert recipe')
        shared_weights = (
            _shared_weight(shared_l1_weights, 2 * intermediate, hidden, device),
            _shared_weight(shared_l2_weights, hidden, intermediate, device),
        )
    return HCUValidatedCall(tokens, bound, clamp, backend, routed_l1, routed_l2, shared_weights)


def _shared_expert(y, tokens, sym_buffer, shared, clamp):
    if tokens == 0:
        return
    (w1, s1), (w2, s2) = shared
    key = (w1.data_ptr(), w2.data_ptr(), w1._version, w2._version)
    cache = sym_buffer._se_cache
    if cache is None or cache[0] != key:
        d1 = (w1.float() * s1).to(torch.bfloat16)
        d2 = (w2.float() * s2).to(torch.bfloat16)
        cache = (key, d1, d2)
        sym_buffer._se_cache = cache
    else:
        d1, d2 = cache[1], cache[2]

    x = sym_buffer.shared_x[:tokens]
    if x.dtype == torch.float8_e4m3fn:
        if sym_buffer.shared_x_sf is None:
            raise ValueError('FP8 shared activations need shared_x_sf')
        x = (x.float() * sym_buffer.shared_x_sf[:tokens]).to(torch.bfloat16)
    gate_up = x @ d1.T
    gate, up = gate_up[:, : sym_buffer.intermediate_hidden], gate_up[:, sym_buffer.intermediate_hidden:]
    gate = gate.clamp_max(clamp)
    up = up.clamp(-clamp, clamp)
    activation = (gate * torch.sigmoid(gate)) * up
    y.add_(activation @ d2.T)


def _update_stats(sym_buffer, tokens, stats):
    if stats is None:
        return
    if torch.cuda.is_current_stream_capturing():
        raise ValueError('cumulative expert stats are not available during graph capture')
    payload = (tokens, sym_buffer.topk_idx[:tokens].cpu())
    gathered = [None] * sym_buffer.group.size()
    dist.all_gather_object(gathered, payload, group=sym_buffer.group)
    local = sym_buffer.layout.local_experts
    low = sym_buffer.rank_idx * local
    high = low + local
    counts = torch.zeros(local, dtype=torch.int64)
    for rank_tokens, ids in gathered:
        flat = ids[:rank_tokens].reshape(-1)
        valid = (flat >= low) & (flat < high)
        if bool(valid.any()):
            counts += torch.bincount((flat[valid] - low).long(), minlength=local)
    stats.add_(counts.to(device=stats.device, dtype=stats.dtype))


def _launch(config, y, sym_buffer, stats):
    tokens = config.tokens
    if config.backend == 'deepgemm':
        if tokens:
            mega.preprocess(sym_buffer._mega, sym_buffer.x[:tokens],
                            sym_buffer.topk_idx[:tokens], sym_buffer.topk_weights[:tokens],
                            tokens)
        mega.launch(y, config.routed_l1, config.routed_l2, sym_buffer._mega, config.clamp)
        if config.shared is not None:
            _shared_expert(y, tokens, sym_buffer, config.shared, config.clamp)
        _update_stats(sym_buffer, tokens, stats)
    else:
        from ..impls.hcu.native import moe as native_moe
        native_moe.decode(y, sym_buffer, config.routed_l1, config.routed_l2,
                          config.clamp, stats)
        if config.shared is not None:
            _shared_expert(y, tokens, sym_buffer, config.shared, config.clamp)


def hcu_fp4_fp4_gc_moe(y, l1_weights, l2_weights, sym_buffer,
                       cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32),
                       activation='swiglu', activation_clamp=None, fast_math=True,
                       num_tokens_bound=None, shared_l1_weights=None, shared_l2_weights=None,
                       shared_recipe=None) -> None:
    """Run HCU W4A8 decode with an optional BF16 shared expert.

    ``fast_math`` is accepted for API compatibility.  The HCU kernel always
    uses the DeepGEMM W4A8 accumulation and activation path.
    """
    config = validate_call(y, l1_weights, l2_weights, sym_buffer,
                           cumulative_local_expert_recv_stats, recipe, activation,
                           activation_clamp, num_tokens_bound, shared_l1_weights,
                           shared_l2_weights, shared_recipe, routed_precision='fp4_fp4')
    _launch(config, y, sym_buffer, cumulative_local_expert_recv_stats)


def hcu_fp8_fp4_gc_moe(y, l1_weights, l2_weights, sym_buffer,
                       cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32),
                       activation='swiglu', activation_clamp=None, fast_math=True,
                       num_tokens_bound=None, shared_l1_weights=None, shared_l2_weights=None,
                       shared_recipe=None) -> None:
    """Run HCU W4A8 decode with an optional BF16 shared expert."""
    config = validate_call(y, l1_weights, l2_weights, sym_buffer,
                           cumulative_local_expert_recv_stats, recipe, activation,
                           activation_clamp, num_tokens_bound, shared_l1_weights,
                           shared_l2_weights, shared_recipe, routed_precision='fp8_fp4')
    _launch(config, y, sym_buffer, cumulative_local_expert_recv_stats)