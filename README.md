# GC (Green Context) MoE — das

GC MoE accelerates mixture-of-experts inference with low-precision decode and
real-time load balance. This repository centres the **Hygon HCU (gfx938 /
BW1100)** routed-decode backend: one expert-parallel decode step runs per-token
activation quantization, a routed dispatch across ranks over HIP IPC peer
buffers, the W1 / SwiGLU / W2 expert GEMMs and the weighted combine. Two engines
share the same `gc_moe.hcu_gc` API — in-repo HIP kernels JIT-compiled with
`hipcc` (default, MXFP4 K32 weights) and a precompiled gfx938 DeepGEMM MegaMoE
kernel (optional).

The upstream project also ships NVIDIA (SM90 / SM100 / SM103 / SM120) and Sail
PPU backends. They are unchanged here and only summarised at the end; see
[docs/README.md](docs/README.md) and the
[upstream repository](https://github.com/alibaba/gc-moe) for them.

## Upstream Attribution

This repository is based on the following fixed upstream baseline:

- Upstream project: GC MoE (Green Context MoE)
- Upstream repository: <https://github.com/alibaba/gc-moe.git>
- Upstream branch: `main`
- Upstream tag: none — the baseline is pinned by commit
- Upstream commit: `65683481af43606df8fb81a46cc41520028f0e41`
  ("build: pin deep-gemm==2.8.2+157a273.cu132 in requirements.txt", 2026-12-08)
- Upstream license: MIT

HCU adaptations, modifications, and original contributions by Hygon Information
Technology Co., Ltd. are licensed under the MIT License.

Modified by Hygon Information Technology Co., Ltd. Original copyright notices and
license terms from the upstream GC MoE project are retained.

The Hygon HCU (gfx938) work is developed on `feat/hcu-gfx938-gc-moe`; the local
`main` follows upstream `main`, and no per-file headers were added.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

## Requirements

- Hygon BW1100 (gfx938) GPUs with DTK/ROCm: `hipcc`, `rocm-smi`, and a PyTorch
  build whose `torch.version.hip` is set. Validated on 8 GPUs in one node
  (expert parallelism 8) with DTK 25.10 and `torch 2.11`.
- Peer-accessible GPUs: the decode path exchanges routed rows and contributions
  through HIP IPC peer buffers, one process per GPU.
- Python 3.10 or later.
- The default `native` backend needs no DeepGEMM. For the optional `deepgemm`
  backend, a gfx938 DeepGEMM wheel whose `deepgemm.mega.SymmBuffer` accepts
  `mode="w4a8"` — or an extracted tree passed through `GC_MOE_HCU_DEEPGEMM`.
- Native kernels need DTK headers with `du_mma.h`/`du_mma.hpp` (the FP8 MMA
  builtins).

The validated geometry is `hidden = 5120`, `intermediate = 2304`, `topk <= 6`;
`hidden / intermediate = 6144 / 2048` is also supported by the DeepGEMM backend.
The 4-bit native path supports any expert count, including 6 experts per rank.

## Quantization formats

HCU takes BF16 activations and MXFP4 or FP8 weights, and chooses the engine's
internal operands itself.

### Routed experts

| Format | Weight storage | Scale granularity | Activations | Engine |
| --- | --- | --- | --- | --- |
| **MXFP4** (checkpoint native) | E2M1, two values per byte, N32/K64 tiled | one E8M0 byte per K32 block **and** one E8M0 byte per output channel | FP8 E4M3 per token | native |
| **code4** | 4-bit codes, one value per nibble, requantized at load | one FP32 per output channel | FP8 E4M3 per token | native |
| **FP8** | E4M3 per channel or per K128 group | FP32 per channel / per K128 group | FP8 E4M3 per token | native |
| **W4A8** | signed INT4, DeepGEMM HIPC N32 | DeepGEMM's own | INT8 per token | DeepGEMM |
| **W8A8** | E4M3, 7D pair32 layout | FP32 per channel | FP8 per token | DeepGEMM |

MXFP4 keeps the checkpoint's block scale, so it is the choice when the original
`K32` scale semantics must be preserved; the per-channel scale is exactly
`2^p`, shipped as a single E8M0 byte and rebuilt in the epilogue with one shift.
`code4` requantizes the same weights once at startup with a per-channel optimum
clip and needs no exponent stream, which removes the per-fragment table build
from the K loop — measured as the fastest of the three 4-bit/FP8 engines (see
below). Both native 4-bit formats read their weights through MUBUF
`buffer_load` instructions by default; `GC_MOE_HCU_BUF_LOAD=0` builds the
compiler-generated global-load variant instead.

### Activations and output

- Inputs are staged as BF16 (`workspace.x`); the native backend quantizes each
  token row to FP8 E4M3 with a per-token scale, the DeepGEMM W4A8 kernel to INT8.
- The intermediate activation after SwiGLU is quantized to FP8 in the fused L1
  epilogue.
- Output `y` is contiguous BF16, already weighted and summed over `topk`.

### Shared experts

A fused shared expert is available (`num_shared_experts`). E4M3 weights are
dequantized once per weight pointer and run as BF16 GEMMs on the same stream, so
the shared path does not change the routed quantization.

### Accuracy

The accuracy harness (`tests/hcu`) compares against a PyTorch reference built
from the same MXFP4 source. On 8 GPUs, `dsv4.1-flash-192` (`H/I = 5120/2304`,
`topk = 6`, 24 experts per rank):

| Format | cosine @ 8 tokens/rank | cosine @ 64 tokens/rank | ranks passing |
| --- | --- | --- | --- |
| MXFP4 | 0.9986574554207469 | 0.9986961232476558 | 8/8 |
| code4 | 0.9986775329968913 | 0.9986985059573357 | 8/8 |

The cross-format spread is at the 1e-4 level (MXFP4 versus code4 kernel outputs
agree to cosine 0.999645 on identical weights), and the output guard reports no
non-finite values.

## Build

`bash build.sh` builds one wheel that contains every backend; HCU kernels are
compiled on first use, not at wheel build time.

```bash
bash build.sh                 # writes dist/*.whl
python -m pip install dist/*.whl

# editable development instead of a wheel
python -m pip install -e .
```

The native HIP kernels are compiled by `hipcc` from
`gc_moe/impls/hcu/hip/decode.cu` the first time a configuration is seen, and
cached under `~/.cache/gc_moe/hcu`. Relevant knobs:

| Variable | Default | Effect |
| --- | --- | --- |
| `GC_MOE_HIPCC` | `hipcc` from `PATH` | Compiler used for the native kernels |
| `GC_MOE_HCU_ARCH` | `gfx938` | Target architecture passed to `hipcc` |
| `GC_MOE_HCU_BUF_LOAD` | `1` | `1` uses MUBUF `buffer_load` (default), `0` the compiler's global loads |
| `GC_MOE_HCU_DEEPGEMM` | unset | Prepend an extracted gfx938 DeepGEMM tree to `PYTHONPATH` in `scripts/run_hcu.sh` |

## Install and select the engine

```bash
source /opt/dtk/env.sh
export LD_LIBRARY_PATH=/opt/mpi/lib:${LD_LIBRARY_PATH:-}

# optional: gfx938 DeepGEMM wheel only for the optional deepgemm backend
python -m pip install --force-reinstall --no-deps /path/to/deepgemm-*-gfx938.whl

export GC_MOE_HCU_BACKEND=native     # default: in-repo HIP kernels, MXFP4 K32
export GC_MOE_HCU_BACKEND=deepgemm   # optional: DeepGEMM MegaMoE
```

Select the backend **before** packing weights and creating the workspace: the
packer and the workspace both read it, and mixing them raises a layout error.

## Quick start

```python
from gc_moe import (
    get_symm_buffer_for_gc_moe_hcu,
    hcu_fp4_fp4_gc_moe,
    transform_weights_for_gc_moe_hcu,
)

# gc-moe defaults: GC_MOE_HCU_BACKEND=native, MXFP4 K32 block-scale weights.
# Set GC_MOE_HCU_BACKEND=deepgemm for the optional DeepGEMM engine.
packed_l1, packed_l2 = transform_weights_for_gc_moe_hcu(
    (l1_weight, l1_scale), (l2_weight, l2_scale),
    routed_precision='fp4_fp4')

workspace = get_symm_buffer_for_gc_moe_hcu(
    group, num_experts, capacity, topk, hidden, intermediate,
    routed_precision='fp4_fp4')

# BF16 staging; native quantizes activations internally.
workspace.x[:tokens].copy_(x[:tokens])
workspace.topk_idx[:tokens].copy_(topk_idx[:tokens])
workspace.topk_weights[:tokens].copy_(topk_weights[:tokens])

out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device='cuda')
hcu_fp4_fp4_gc_moe(out, packed_l1, packed_l2, workspace,
                   activation_clamp=10.0, num_tokens_bound=capacity)
```

The native backend defaults to MXFP4 with the checkpoint's K32 block scales;
`GC_MOE_HCU_MXFP4=0` disables that default and `GC_MOE_HCU_CODE4=1` selects
the optional per-channel code4 table before packing. Every rank must call decode
in the same order with a common `num_tokens_bound`. The native backend uses HIP IPC buffers, device epoch flags
and device-built route tables for publication, dispatch and contribution
readiness — no host read-back or host barrier on the decode path. Graph capture
is not supported yet.

To serve from SGLang, install the `integrations/megamoe` package and set
`SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe`; it exposes exactly the three entry points
SGLang's HCU MoE layer calls. See [docs/hcu/README.md](docs/hcu/README.md#running-the-routed-experts-from-sglang).

## Testing

`scripts/run_hcu.sh` launches one process per GPU through
`torch.distributed.run`; `test` runs the accuracy harness, `bench` the decode
benchmark, and `--w4a4` / `--w4a8` / `--shared` pick the entry point.

```bash
# smoke: 8 experts, default native MXFP4 backend
bash scripts/run_hcu.sh test --experts 8 --capacity 64 --tokens 0 1 8 32 64

# same geometry with the optional DeepGEMM backend
bash scripts/run_hcu.sh test --deepgemm --experts 8 --capacity 64 --tokens 0 1 8 32 64

# production geometry (EP8, 192 experts = 24 per rank), MXFP4 default + code4 opt-in
bash scripts/run_hcu.sh test --native --experts 192 --capacity 64 --tokens 8 64
GC_MOE_HCU_CODE4=1 bash scripts/run_hcu.sh test --native --experts 192 --capacity 64 --tokens 8 64

# 6 experts per rank (48 total)
bash scripts/run_hcu.sh test --native --experts 48 --capacity 64 --tokens 8 64

# throughput sweep, 1..64 tokens per rank
bash scripts/run_hcu.sh bench --native --experts 192 \
    --capacity 64 --tokens $(seq -s ' ' 1 64) --warmup 5 --iters 20

# DeepGEMM W8A8 phased decode for comparison
GC_MOE_HCU_DG_MODE=w8a8 MEGAMOE_W8A8_DECODE_OPT_ENABLE=1 \
  bash scripts/run_hcu.sh bench --deepgemm --experts 192 --capacity 64 \
      --tokens 8 16 32 --warmup 5 --iters 20

# DeepGEMM W4A8 (signed INT4 weights, INT8 activations; default DG mode)
bash scripts/run_hcu.sh bench --deepgemm --experts 192 --capacity 64 \
    --tokens 8 16 32 --warmup 5 --iters 20
```

`bench` reports the slowest rank's per-step latency; `--routing global` spreads
top-k ids across all experts like production EP (the default keeps them local so
the reference stays exact), and `--warmup` / `--iters` control the timing loop.

## Performance

8× BW1100 (gfx938), EP8, `hidden/intermediate = 5120/2304`, `topk = 6`,
24 experts per rank, capacity 64, single request-order decode step. Latency is
the slowest rank, median of repeated runs; bandwidth is the per-rank weight
stream (`430.5 MiB` MXFP4, `405.9 MiB` code4 and DeepGEMM W4A8, `810.9 MiB`
FP8) divided by the step time, against a measured read peak of 1897 GB/s.

| tokens/rank | MXFP4 | **code4** | DeepGEMM W8A8 phased | DeepGEMM W4A8 |
| --- | --- | --- | --- | --- |
| 8 | 425 µs | **377 µs** | 500 µs | 630 µs |
| 16 | 429 µs | **390 µs** | 502 µs | 629 µs |
| 32 | 459 µs | **431 µs** | 513 µs | 629 µs |
| 64 | **545 µs** | 599 µs | 651 µs | 624 µs |

| tokens/rank | MXFP4 | code4 | FP8 | DeepGEMM W4A8 |
| --- | --- | --- | --- | --- |
| 8 | 1063 GB/s (56%) | **1130 GB/s (60%)** | 1643 GB/s (87%) | 676 GB/s (36%) |
| 16 | 1053 GB/s (55%) | **1091 GB/s (58%)** | 1607 GB/s (85%) | 677 GB/s (36%) |
| 32 | 983 GB/s (52%) | **988 GB/s (52%)** | 1517 GB/s (80%) | 677 GB/s (36%) |
| 64 | **828 GB/s (44%)** | 710 GB/s (37%) | 1374 GB/s (72%) | 682 GB/s (36%) |

Reading the numbers:

- **code4 is the fastest engine at 8–32 tokens; MXFP4 overtakes at 64.**
  code4 cuts the step time by 6–11% against MXFP4 and 23–27% against the
  native FP8 path over 8…32 tokens per rank, because it removes the
  per-fragment MXFP4 table build from the K loop while carrying 5.7% fewer
  weight bytes. At 64 tokens the pipelined MXFP4 schedule is 9% faster than
  code4 and 16% faster than DeepGEMM's phased FP8 kernel. Both native 4-bit
  paths finish ahead of DeepGEMM W8A8 phased at every token count (8–25% lower
  latency).
- **DeepGEMM W4A8 is the slowest DeepGEMM path at small token counts.** Its
  signed-INT4 weights use the same 405.9 MiB per-rank stream as code4, but the
  installed wheel runs W4A8 through the unified multi-kernel flow (the fused
  decode-phased kernel is W8A8-only), so it lands at 630/629/629/624 µs and
  ~36% of peak bandwidth, 22–26% behind its W8A8 phased sibling at 8–32
  tokens; at 64 tokens it edges past W8A8 phased (624 versus 651 µs) but
  stays behind both native 4-bit paths.
- **FP8 reaches the highest bandwidth but loses on bytes**: its per-step stream
  is 1.9× the 4-bit one, so 80–87% of peak still loses to both 4-bit paths at
  every token count and trails DeepGEMM's phased FP8 kernel by 4–9% at 8–32
  tokens (it is only 5% faster at 64).
- **The curve is flat from ~8 to ~32 tokens** because each rank already receives
  `tokens × topk` routes over its 24 experts (22 of 24 are touched at 8 tokens)
  and the rows per expert stay inside one 16-row M tile. Below that the step is
  launch-bound instead: the nine kernel launches cost ~130 µs of host time
  (graph capture would remove it, but the native path does not support capture
  yet).
- Kernel level (slowest rank, single-M schedules, 2/4/8/16 rows per expert):
  MXFP4 L1/L2 is 219.7/120.0, 222.5/121.6, 249.0/132.8 and 371.1/206.5 µs;
  code4 is 179.7/104.5 µs at 2 rows. The MXFP4 fold is now software-pipelined
  with the MMA issue — the next K step's loads are issued before the wait on
  the current ones, the folds are interleaved with the MMAs they feed and both
  K32 halves share one accumulator set — cutting VGPR from 188/179 to 124/115
  (N128 single-M, two CTAs/CU), 108/110 to 81/78 (N64, three CTAs/CU) and 256
  to 162/156 (MT2). The retuned ladder selects MT2 from 8 (L1) / 9 (L2) rows
  per expert.
- **With few experts the balance flips.** At 6 experts per rank (48 total) the
  weights are only ~108 MiB, so the step stops being weight-bound: DeepGEMM's
  phased FP8 kernel is already fastest at 1 token (153 µs versus 171–174 µs),
  the three paths are within ~15 µs at 4–8 tokens (181–204 µs), and from 16
  tokens up it takes over (207 µs versus 234–259 µs for the 4-bit paths, and
  397 µs versus 536–540 µs at 64 tokens) because it keeps three CTAs per CU
  while the 4-bit MT2 ladder drops to one. DeepGEMM W4A8 stays at ~540–570 µs
  at 6 experts per rank, behind the phased W8A8 path at every token count.

Full measurement records, per-kernel schedules and the rejected experiments are
in [docs/hcu/README.md](docs/hcu/README.md).

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `GC_MOE_HCU_BACKEND` | `native` | Decode engine: `native` or `deepgemm` (`hip` is a native alias) |
| `GC_MOE_HCU_DEEPGEMM` | unset | Prepend a gfx938 DeepGEMM tree to `PYTHONPATH` |
| `GC_MOE_HCU_MXFP4` | `1` | Native 4-bit MXFP4 path with the checkpoint's K32 block scales (`0` disables) |
| `GC_MOE_HCU_CODE4` | unset | Optional native 4-bit per-channel constant-table path (`1` enables) |
| `GC_MOE_HCU_DG_MODE` | `w4a8` | DeepGEMM operand mode: `w4a8` or `w8a8` |
| `GC_MOE_HCU_NTILE` | `auto` | Force the native N tile: `auto`, `128` or `64` |
| `GC_MOE_HCU_MTILE` | `3` | M-tile grouping for the native N128 path (`1` disables MT2/MT3) |
| `GC_MOE_HCU_SPLIT_K` | `4` | Warps per CTA that split K (`0` disables) |
| `GC_MOE_HCU_BUF_LOAD` | `1` | MUBUF weight loads; `0` rebuilds with global loads |
| `GC_MOE_HIPCC` | `hipcc` | Compiler for the native kernels |
| `GC_MOE_HCU_ARCH` | `gfx938` | Native kernel target architecture |
| `GC_MOE_NUM_HCUS` | `8` | Ranks launched by `scripts/run_hcu.sh` |
| `GC_MOE_HCU_PHASE_TIME` | unset | `1` prints per-stage GPU/host time of a native step |
| `GC_MOE_HCU_IPC_DEBUG` | unset | `1` prints route counts and magnitudes once per step |

## Interfaces

Exported from `gc_moe.hcu_gc` and re-exported by `gc_moe`:

| Interface | Purpose |
| --- | --- |
| `HCUGCSymmBuffer` | Own BF16 activation staging, top-k routes and the backend workspace |
| `get_symm_buffer_for_gc_moe_hcu` | Allocate the workspace for a routed precision and EP group |
| `transform_weights_for_gc_moe_hcu` | Pack routed MXFP4/FP8 weights for the selected engine |
| `hcu_fp4_fp4_gc_moe` | Run decode with a `routed_precision="fp4_fp4"` workspace |
| `hcu_fp8_fp4_gc_moe` | Run decode with a `routed_precision="fp8_fp4"` workspace |

Both entry points run the same HCU engine and differ only in the workspace
precision they validate.

## Other backends

The upstream NVIDIA and Sail PPU implementations are carried unchanged. NVIDIA
GPUs (SM90, SM100/SM103, SM120) run the Green Context operators
(`fp8_fp4_gc_moe`, the ECO and NVFP4 variants, the Kimi K3 path) with FP8/FP4 or
NVFP4 routed experts; Sail ZW-M890P runs W4A4/W4A8 routed decode with an
optional fused W8A8 shared expert. Their contracts, figures and configuration
are documented upstream: [docs/README.md](docs/README.md), the per-generation
notes under [docs/sm100](docs/sm100), [docs/sm90](docs/sm90),
[docs/sm120](docs/sm120) and [docs/ppu](docs/ppu), plus the interface tables in
`gc_moe/apis`.

## License

GC MoE is released under the [MIT License](LICENSE). The Hygon HCU
contributions are registered in [NOTICE](NOTICE).

## Acknowledgments

GC MoE draws inspiration from [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). Thank their
developers for their open-source contributions.

## Citation

If you use GC MoE in your research, please cite:

```bibtex
@misc{gcmoe2026,
  title = {{GC MoE} accelerates mixture-of-experts inference with low-precision decode and real-time load balance for {NVIDIA GPUs} and {Sail PPUs}.},
  author = {{Alibaba Group}},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/alibaba/gc-moe}},
}
```
