# HCU gfx938 GC MoE

This directory documents the Hygon BW1100 (gfx938) backend.  The
PPU/Sail implementation under `gc_moe/ppu_gc`, `gc_moe/impls/ppu`,
`tests/ppu`, and `benchmarks/ppu` is unchanged.

## Execution route

The HCU backend keeps the same public shape as the PPU API but uses the
gfx938 DeepGEMM MegaMoE W4A8 kernel (INT4 weights, INT8 activations):

| Layer | HCU gfx938 | PPU ZW-M890P |
| --- | --- | --- |
| Package | `gc_moe.hcu_gc` | `gc_moe.ppu_gc` |
| Implementation | `gc_moe/impls/hcu` | `gc_moe/impls/ppu` |
| Engine | `deepgemm.mega` W4A8 (HIP) | Sail Tensor Cell JIT |
| Routed weights | MXFP4 input, requantized to signed INT4 per channel + HIPC N32 | MXFP4 Tensor Cell packets |
| Activations | BF16 staged, quantized to INT8 inside `mega_moe_preprocess` | MXFP4 or FP8 staged by the caller |
| Shared expert | BF16 GEMM on the routed output | W8A8 PTPC on a side stream |

Both `hcu_fp4_fp4_gc_moe` and `hcu_fp8_fp4_gc_moe` run the same HCU W4A8
engine.  The two entry points exist to mirror the PPU API and validate the
workspace precision.  The HCU W4A8 MegaMoE kernel has dedicated instances for
`hidden/intermediate = 5120/2304` and `6144/2048`; other geometries raise a
clear error instead of silently falling back to a different precision.

## Requirements

- Hygon BW1100 (gfx938) with DTK/ROCm, `hipcc`, and `rocm-smi` visible.
- A gfx938 DeepGEMM wheel whose `deepgemm.mega.SymmBuffer` accepts
  `mode="w4a8"` and which exports `w4a8_mega_moe` and
  `mega_moe_preprocess_int8`.  The older W8A8-only wheel raises a clear
  error at workspace creation.
- PyTorch with HIP backend (`torch.version.hip` is set).

Install the gfx938 wheel (the older W8A8-only wheel must be replaced or
bypassed):

```bash
python -m pip install --force-reinstall --no-deps /path/to/deepgemm-*-gfx938.whl
```

Alternatively, point `GC_MOE_HCU_DEEPGEMM` at an extracted/installed
DeepGEMM tree when the new wheel is not the default `deepgemm` on `sys.path`:

```bash
export GC_MOE_HCU_DEEPGEMM=/path/to/deepgemm-gfx938
```

## Build and test

```bash
bash build.sh
python -m pip install dist/*.whl

# Quick 8-expert smoke (fast; still EP8)
bash scripts/run_hcu.sh test --experts 8 --capacity 64 --tokens 0 1 8 32 64

# Full dsv4.1-flash geometry (EP8, 384 experts)
bash scripts/run_hcu.sh test --model dsv4.1-flash --capacity 64

# W4A8 entry point and fused shared expert
bash scripts/run_hcu.sh test --w4a8 --shared --experts 8

# Benchmark
bash scripts/run_hcu.sh bench --w4a8 --experts 8
```

The accuracy test compares against a PyTorch reference built from the same
signed INT4 weight quantization and the same INT8 activation quantization as
the kernel.  It checks the BF16 output (cosine, max absolute error and
relative L2 error across all ranks), the output guard region, input
preservation, and per-expert receive counts.  The default small-token BM16
path is accepted at cosine > 0.995, max absolute error < 1e-2 and relative L2
error < 0.1; forcing `W4A8_BM=64` follows the wider-tile accumulation and
agrees more tightly with the reference GEMMs.

## Workspace usage

```python
import torch
import torch.distributed as dist
from gc_moe import (
    get_symm_buffer_for_gc_moe_hcu,
    hcu_fp8_fp4_gc_moe,
    transform_weights_for_gc_moe_hcu,
)

# Routed weights are (packed MXFP4 uint8, UE8M0 uint8) pairs, exactly like PPU.
packed_l1, packed_l2 = transform_weights_for_gc_moe_hcu(
    (l1_weight, l1_scale), (l2_weight, l2_scale),
    routed_precision='fp8_fp4')

workspace = get_symm_buffer_for_gc_moe_hcu(
    group, num_experts, capacity, topk, hidden, intermediate,
    routed_precision='fp8_fp4')

# BF16 staging; the kernel quantizes to INT8 internally.
workspace.x[:tokens].copy_(x[:tokens])
workspace.topk_idx[:tokens].copy_(topk_idx[:tokens])
workspace.topk_weights[:tokens].copy_(topk_weights[:tokens])

out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device='cuda')
hcu_fp8_fp4_gc_moe(out, packed_l1, packed_l2, workspace,
                   activation_clamp=10.0, num_tokens_bound=capacity)
```

All ranks must call decode in the same order.  `num_tokens_bound` is validated
against the capacity; the gfx938 kernel derives its schedule from each rank's
actual token count.  `cumulative_local_expert_recv_stats` is updated from a
host-side gather of the staged top-k indices, so it is not available during
graph capture.  The shared-expert path dequantizes E4M3 weights once per
weight pointer and runs BF16 GEMMs on the same stream.

## Validated results

Measured on 8x BW1100 (gfx938) with DTK 25.10 and the gfx938 DeepGEMM wheel
`2.1.0+das.dtk26041.cef5180` (the older `2.1.0+dtk2604` wheel predates W4A8):

| Check | Result |
| --- | --- |
| Accuracy, EP8, 384 experts | 8/8 ranks passed at 0/1/8/32/64 tokens |
| Cosine vs same-quantization reference | 0.9965 - 0.9992 |
| Max absolute error / relative L2 | <= 5.6e-3 / <= 0.084 |
| Fused BF16 shared expert, 8 experts | 8/8 ranks passed, cosine >= 0.9998 |
| Decode latency, EP8, 384 experts | 320 / 845 / 1137 / 1239 us at 1 / 8 / 32 / 64 tokens |

The benchmark excludes the optional expert-statistics gather (it passes
`stats=None`); the test includes it.