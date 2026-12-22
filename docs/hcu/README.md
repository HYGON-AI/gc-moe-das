# HCU gfx938 GC MoE

This directory documents the Hygon BW1100 (gfx938) backend.  The PPU/Sail
implementation under `gc_moe/ppu_gc`, `gc_moe/impls/ppu`, `tests/ppu`, and
`benchmarks/ppu` is unchanged.

## Execution routes

HCU has two selectable decode backends.  Both expose the same `gc_moe.hcu_gc`
API and share the BF16 activation/top-k staging contract.

| Backend | Engine | Status |
| --- | --- | --- |
| `native` (default) | Own HIP FP8 MMA kernels + HIP IPC peer buffers; MXFP4 K32 weights by default | Default |
| `deepgemm` | `deepgemm.mega` W4A8/W8A8 MegaMoE (HIP, precompiled) | Optional |

Select the backend **before** packing weights and creating the workspace:

```bash
export GC_MOE_HCU_BACKEND=native     # default
export GC_MOE_HCU_BACKEND=deepgemm   # optional DeepGEMM MegaMoE backend
```

The `scripts/run_hcu.sh` runner also accepts `--deepgemm` and `--native`.
Packing the weights with one backend and launching the other produces a clear
layout error.

| Layer | HCU gfx938 | PPU ZW-M890P |
| --- | --- | --- |
| Package | `gc_moe.hcu_gc` | `gc_moe.ppu_gc` |
| Implementation | `gc_moe/impls/hcu` | `gc_moe/impls/ppu` |
| Routed weights | MXFP4 input; native default keeps MXFP4 K32 block scales (code4 / FP8 opt-in), DeepGEMM keeps signed INT4/HIPC N32 or FP8 | MXFP4 Tensor Cell packets |
| Activations | BF16 staged; native quantizes to per-token FP8, DeepGEMM to INT8 | MXFP4 or FP8 staged by the caller |
| Tensor core | Native uses `du_mma` FP8 MMA (16x16x32); DeepGEMM uses its own W4A8 kernel | `ppu.tc02` Tensor Cell MMA |
| Dispatch/combine | Native: HIP IPC uncached peer buffers; DeepGEMM: its IPC kernel | Sail peer mailboxes |
| Shared expert | BF16 GEMM on the routed output | W8A8 PTPC on a side stream |

Both `hcu_fp4_fp4_gc_moe` and `hcu_fp8_fp4_gc_moe` run the same HCU engine.
The two entry points mirror the PPU API and validate the workspace precision.
Supported geometries are `hidden/intermediate = 5120/2304` and `6144/2048`;
the native FP8 path validates the 5120/2304 topk<=6 geometry.

### DeepGEMM backend

Uses the gfx938 DeepGEMM MegaMoE W4A8 kernel and HIPC N32-packed weights.
It owns the peer-visible symmetric buffer and runs dispatch and combine inside
the vendor kernel.

### Native HIP backend

Mirrors the PPU structure with our own kernels:

- `decode.cu`: per-token FP8 row quantization, grouped FP8 MMA GEMM using the
  DTK `du_mma` 16x16x32 builtins, SwiGLU + FP8 quantization, weighted combine.
  Routed per-channel weights are packed into fragment-interleaved N32/K32
  tiles: for every expert, N32 tile and K32 tile, each lane's 16-byte load
  holds the two N16 B fragments consumed by the two `du_mma` calls, so one
  vector load feeds both MMAs directly from VGPRs.  Weight bytes never enter
  LDS on the default path; LDS only holds the 16x32 FP32 output tile.  This
  is the fastest native compute path and is enabled by default.
  For the fused L1 path the gate/up rows are interleaved in groups of eight:
  each N16 accumulator holds eight gate columns and the matching eight up
  columns, and the SwiGLU epilogue pairs column c with c+8 inside the same
  tile.  The legacy 16/16 interleave is kept for `GC_MOE_HCU_REG_LAYOUT=0`.
  For large token counts the N64 kernel covers two consecutive N32 weight
  blocks per CTA.  Both blocks keep the 16-byte lane layout, so every load
  is a fully coalesced 1 KB stream; the CTA halves A traffic and the CTA
  count while issuing eight independent MMA chains per warp.  It reads the
  same packed weights as N32 and is the default.  When experts average at
  least 12 routed rows, both layers switch to N128: four adjacent N32
  blocks per CTA, eight N16 tiles, two 16 KB LDS phases.  The high-row path
  groups M tiles so each B fragment is shared: L1 greedily runs groups of
  three through the MT3 schedule and the trailing one/two-tile group through
  MT2, while L2 runs up to three tiles per CTA.  This halves the weight
  re-read for experts spanning more than one 16-row tile and keeps the same
  cost when they do not, so hot experts with 33-48 rows no longer fall back
  to a second weight read.  `GC_MOE_HCU_MTILE=2` selects the MT2-only N128
  kernel, `=1` (or `GC_MOE_HCU_MT2=0`) drops to single-M.
  `GC_MOE_HCU_NTILE=128` forces N128 on both layers, `=64` disables it,
  and `=32` restores the N32 kernel; `=96` is retired and treated as auto.
  The N64 and N128 weight/activation loads are asm MUBUF
  `buffer_load_dwordx4`/`dwordx2` (`offen`, 32-bit byte offsets) by default;
  `GC_MOE_HCU_BUF_LOAD=0` rebuilds with `-DHCU_BUF_LOAD=0` and the
  compiler-generated global loads.  The 4-bit paths use the same instruction
  with two resource descriptors - one for the nibble stream, one for the K32
  shifts - and one `vmcnt(0)` per iteration before the pair is folded, so a
  4-bit expert's buffer base is `e * N*K/2` (one byte per weight) while FP8
  keeps `e * N*K`.  Both paths are bit-identical (verified elementwise), and the
  32-bit offset means a launch is refused if one expert's stream would exceed
  4 GiB.  Measured with both builds from the same tree (E=24, rows/expert
  2..16): per-channel 4-bit gains 4.3..7.0% on both layers, MXFP4 -1.7..+0.8%
  (noise), and end to end that is 365/374/417 us against 412/423/462 at 8/16/32
  tokens per rank for code4, with MXFP4 unchanged.  The N128 L1 hybrid drains
  with a full `vmcnt(0)` because partial manual waits interact badly with
  interleaved MT2/MT3 groups.
  The per-channel GEMM splits K across four warps.  L1 gives each warp one
  contiguous K range; L2 interleaves K in `warps * KPAR` groups so the
  concurrent loads of the four warps form one compact HBM window.  Each
  warp issues KPAR independent K32 MMA chains per accumulator (KPAR2 for
  single-M/MT2, KPAR1 for MT3), and the warps' FP32 partial tiles are
  reduced through LDS once before the scale/SwiGLU epilogue.
  `GC_MOE_HCU_SPLIT_K=0` restores the single-warp GEMM.  The grouped
  quantize kernels (input rows and routed activations) process eight bf16 per
  thread as one 16 B read and one 8 B fp8 write; the output is bit-identical
  and the kernel is 27-39% faster.
  `GC_MOE_HCU_REG_LAYOUT=0` restores the legacy 16x32 K-major layout, where
  B tiles are staged into LDS with 16-byte cooperative loads and a
  double-buffered K64 pipeline; the register-direct layout is the default.
  Its grid uses the N-tile index as `x` and the expert index as `y`, so all
  N tiles of one expert run consecutively and stream that expert's weight
  matrix sequentially; this was materially faster than expert-fastest dispatch at
  both 8 and 32 token/rank.  The grouped K128 kernel keeps the LDS path from
  one row per expert because its FP32 group accumulator raises register
  pressure even when the row count is one.

  For multi-expert local groups the L1 epilogue applies SwiGLU and writes a
  BF16 mid matrix; a per-route FP8 quantizer then feeds L2.  This removes the
  standalone SwiGLU kernel and the 2x gate-up intermediate buffer.  The FP8
  activations and the top-k ids are staged straight into the uncached IPC
  buffers: each source quantizes a token row once and its peers pull the fp8
  codes plus the row scale, and the id table is int16 instead of int32.
  Large EP groups use a 1Mx2N variant with a smaller register footprint;
  small EP groups use 4Mx2N.
  Workgroup barriers use `s_waitcnt lgkmcnt(0); s_barrier` rather than
  `__syncthreads`, which also orders global memory on HCU.
- `ipc.py`: HIP IPC uncached symmetric buffers.  Each rank owns
  `x_all` (fp8 codes) plus `xs_all` (one row scale) and publishes them; peers
  pull the routed rows.  Contributions live in a bf16 `contrib` buffer, which
  is exact because the per-route down output is bf16 as well.
- `moe.py`: route construction, local expert launch, scatter and combine.
  For MXFP4 routed weights one decode is eight HIP kernels:
  `quantize_route_fp8` (input FP8 + id staging + route table in one launch),
  `dispatch_rows_fp8` (routed row pull), the L1 GEMM, `quantize_routes_fp8`
  (SwiGLU + FP8), the L2 GEMM, `scatter_contrib` (unless the L2 schedule has
  a scatter epilogue), `wait_done` and `combine_owners`.  Other routed formats
  keep the separate `quantize_rows_fp8_ids` and `route_build` kernels, and pay
  one extra launch.
  Four per-rank epoch slots carry readiness instead of a single barrier:
  `flags[0]` the int16 id table (published by block 0 of the quantize kernel,
  so the exchange overlaps with the quantization), `flags[2]` the local FP8
  activations (published by `route_build` on the non-MXFP4 path, or by the
  last quantize block of `quantize_route_fp8` after a system-scope fence),
  `flags[1]` the scattered contributions and `flags[3]` the block completion
  counter reset by the last quantize block.  The dispatch waits on `flags[2]`
  of the single source each row comes from, so a slow rank delays only its own
  rows rather than the whole step.  Route counting, prefix offsets and route
  construction run in one block on the device.  Combine reads only the owning
  rank's contribution for each route, which removes the per-call zeroing of
  the full contribution buffer.  The decode path has no host barrier, no
  `torch.cuda.synchronize`, no device-to-host copy and no RCCL metadata
  exchange.

  The MXFP4 quantize+route fusion overlaps the route build with the row
  quantization and removes one launch (1-5% faster end to end from 8 to 128
  tokens).  Fusing the dispatch into the L1 GEMM was measured slower because
  peer activation reads and per-source waits enter the GEMM critical path;
  fusing `wait_done` into `combine_owners` or into the scatter tail was also
  slower (per-block spinning and per-thread system fences across the scatter
  grid), so the one-block handshake stays separate.

  Fused EPLB (the compact int32 `eplb_meta` logical-to-physical copy table)
  has almost no fixed overhead on the MXFP4 path after three changes.  Block 0
  of `quantize_route_fp8` counts global routes per logical expert from the
  gathered ids and keeps a replicated expert on its primary copy unless that
  count exceeds 32 routes (about one weight pass); only hot experts split
  routes over both copies.  The same block precomputes a rank-local int16
  combine-owner table for every local route (-1 when skipped), so the combine
  does one int16 load per route instead of an EPLB lookup and integer division
  per hidden vector.  Finally `hcu_eplb_plan` picks primary copies with
  `eplb_balanced_bases` so the per-rank active-slot counts stay balanced when
  replicas stay idle; with the default first-slot base the slowest rank keeps
  two extra active experts (+4%) under uniform routing.  Measured on four
  ranks with uniform routing, balanced EPLB overhead is ~3-7 us (0.4-0.9%) at
  32 and 64 tokens per rank, down from ~30-40 us before.  The non-MXFP4 route
  build and combine fallback keep the always-split lookup.

  A persistent version of the same pipeline (one launch, whole-grid phase
  barriers, the structure of DeepGEMM's `decode_phased`) was implemented and
  measured, and is not kept: 887 us against 446 us for the staged chain at 8
  tokens per rank.  Phase stamps from block 0 (1.9 GHz, best iteration) show
  where the time goes: quantize 15 us, route build 8 us, dispatch 4 us, L1
  264 us, quantize mid 6 us, L2 137 us, scatter 3 us, completion 16 us, combine
  5 us.  So the launches cost almost nothing - the ~60 us between the staged
  chain and the sum of its two GEMMs is real work plus the cross-rank
  handshakes, and those are already per-source in the staged path.  What
  `decode_phased` buys beyond fusion is algorithmic: relaxed ordinals with an
  in-register expert prefix scan (no offsets array and no route-build block),
  the scatter fused into the G2 epilogue with per-row source metadata, and
  packed 16-byte combine rows.  The first two only pay if the route build or the
  scatter are on the critical path, which here they are not (8 us and 3 us), and
  the epilogue scatter measured neutral-to-worse.  The persistent grid also
  idles the whole machine at each barrier while the slowest rank catches up,
  which is what the run-to-run spread (L1 254..428 us for the same step shape)
  comes from.

  Only the N64 L2 schedules carry a scatter epilogue that writes each down row
  straight into the source rank's contribution buffer.  Every other schedule
  returns the rows and a separate `scatter_contrib` pass moves them, because
  that measured 5..7% faster end to end than forcing N64 to get the fused
  epilogue (E=192, 8 ranks, 8/16/32 tokens per rank: 445.5/452.0/489.1 us
  against 469.7/480.3/524.7).  Giving the N128 epilogue a scatter store of its
  own was measured too: neutral at 2.7 rows per expert and about 1% slower
  above that, since its peer stores contend with the weight stream that the
  standalone pass no longer overlaps.

  The dispatch keeps one block per route row.  A source-driven fan-out (one
  block per (source, token), reading the row once and storing it to every
  destination) was implemented and measured: 1..3% slower end to end
  (450.5/464.4/499.0 us against 444.9/451.8/488.5), because a token's
  duplicate peer reads are a few hundred KB against 451 MB of routed weights
  per step, while the fan-out serialises one block's stores where the row-wise
  dispatch keeps one block per row.

Routed experts accept either the MXFP4-derived per-channel FP8 layout or a
grouped FP8 layout with one FP32 scale per K128 group (`--routed-fp8-group
128`).  The grouped kernel flushes the MMA accumulator into an FP32 total at
every 128-element K boundary, then applies the per-token activation scale in
the epilogue.

### Why the latency is flat between eight and thirty-two tokens

A decode step's per-rank route count is `tokens * topk` (each rank owns all of
its own tokens' routes), so at 8 tokens with topk 6 that is 48 routes spread over
the rank's 24 experts: 22 of the 24 already carry a route, i.e. 92% of the
routed weight stream is read.  Rows per expert only grow from 2 to 8 over that
range, which stays inside one 16-row M tile, so the GEMM reads the same bytes and
issues the same MMA count.  What is left is the side work that does scale
(quantize, dispatch, scatter, combine), a few microseconds.  Scaling therefore
only appears below ~8 tokens, where fewer experts are touched at all:

| tokens/rank | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| step (us) | 195.6 | 265.1 | 334.5 | 449.4 | 456.7 | 493.2 |
| experts touched | ~5 | ~10 | ~15 | 22 | 23.6 | 24 |
| host share | 61% | 49% | 39% | 29% | 29% | 26% |

Below ~4 tokens the step turns launch-bound rather than weight-bound: nine
launches cost ~130 us of Python and ctypes, measured as 3.5 us per launch,
0.21 us per `c_void_p`, and 5.3 us for `torch.cuda.current_stream(dev)` against
0.28 us for `torch._C._cuda_getCurrentRawStream`.  The raw accessor and a
pointer cache cut that from ~150 to ~130 us; the rest only disappears under CUDA
graph capture, which is what the serving path does (`--cuda-graph-max-bs-decode`),
so the bench numbers for one to four tokens are pessimistic by construction.
There is no kernel-side fix for the 8..32 plateau: the bytes and the tile count
are already minimal.  The lever there is the format - code4's constant lookup
table is 4..14% faster at the same token counts, and its bytes are 5.7% smaller.


### K32 block scale: how the dequantisation can be done

The MXFP4 path above is the K32-granularity option: one scale per 32 K elements
per output channel.  Because that scale varies along K it cannot be factored out
of the sum, so it has to be applied *before* the accumulator is finished.  Four
routes were implemented and measured (single GPU, per-operand conversion cost,
E=192, L1+L2 at 16 rows/expert):

| route | where the block scale is applied | cost | verdict |
| --- | --- | --- | --- |
| fold into the lookup table | per fragment, `LUT + (shift << 2)` | 23 instr / 16 elements (8 of them the table rebuild) | **the floor**, used by the MXFP4 path |
| flush the accumulator per block | after each `du_mma`, 4 FMA + 4 zero + 4 scale loads | +77..117% | rejected |
| park the result in LDS per MMA | one 16-byte `ds_write_b128`, then read back | +13.5..21% for the store alone | rejected |
| store pre-scaled bytes | none (the byte already holds the scale) | weight bytes double | rejected |

Two facts bound the search.  A `du_mma` covers exactly one K32 block, so a
per-block flush happens eight times per K iteration; and one lane's sixteen
nibbles straddle two K32 blocks, so a fragment always needs two different
shifts - hence two table rebuilds, not one.  Folding the shift into the table
costs 8 instructions per 16 elements and is exact (a power-of-two multiply only
shifts the E5M2 exponent); everything that applies the scale later costs at
least 13% of the whole kernel.

Splitting the source's per-(channel, K32) exponent into two parts is what keeps
the per-block work at eight instructions.  The per-channel part is an exact
power of two (`2^p`, the smallest block exponent of that channel), so it
multiplies the output once in the fp32 epilogue instead of riding along every
fragment.  It is stored as the same E8M0 byte the source uses (`p + 127`), one
byte per output column, and the epilogue rebuilds the float with a single shift
(`byte << 23`): a 128-column tile's scale slice is then one cache line instead
of four, and the per-element cost is a byte load instead of a 4-byte one.
Measured end to end the byte form is neutral (445/454/489 us before and after,
8/16/32 tokens per rank), so it is the footprint that improves, not the time -
which is expected, because the table fold and the weight stream dominate the
epilogue.  The per-channel-4-bit format keeps fp32 there: its scale is `amax / k`
chosen to minimise the requantisation error, i.e. a general float, and rounding
it to bf16 or an exponent byte would undo that choice.

With the software-pipelined MXFP4 kernels the schedule sweep moves (slowest
rank, dsv4.1-flash-192 with 24 local experts, tokens 20/28/32/36/48/64):
L1 N64 below ~7 routed rows per expert (225.8 vs 227.1 us at 20 tokens), N128
in the 7..8 band (229.2 vs 232.2 at 28), MT2 from 8 rows (239.2 vs 245.0 at
32, 250.4 vs 280.5 at 48, 273.2 vs 369.9 at 64); L2 N128 below 9 rows
(132.9 vs 137.2 at 32), MT2 from 9 (136.8 vs 141.0 at 36, 145.7 vs 154.5 at
48, 166.1 vs 206.4 at 64).  So the remaining gap is inside the fold, not in
the schedule.

## Why the fold cannot be made cheaper

A table costs four instructions: one `v_perm` to broadcast the shift into every
byte, one `v_and 0xffffff00` to hold the magnitude-0 entry at zero, and one add
per table word.  A fragment needs two tables, so eight instructions per sixteen
elements is the minimum, and every alternative measured or reasoned about is at
or above it: re-adding the shift after the permute needs four masks instead of
two; a sixteen-entry table cannot be indexed by a permute; pre-broadcasting the
shift at pack time quadruples the exponent stream; swapping which word holds the
zero entry keeps the count.

Dropping the mask is unsafe, which is worth recording because it looks free: the
zero entry would then become `4 * shift`, i.e. `2^(shift - 15)` against a block
scale of `2^(pmin + shift)`, so the error is `2^(-15 - pmin)` of the scale.  That
is 0.4% for a typical channel (`pmin = -7`) but 50% once `pmin` reaches the
packer's -14 clamp - as large as the first non-zero code.

The cost is measurable: with a diagnostic build whose table is constant (the
exponent load kept alive) the fold is worth 12..15% of the kernel, and the
achieved weight bandwidth drops from 93% of the peak to 79%.  At 16 rows/expert
the N128 kernel moves 393 MB in 262.5 us (1496 GB/s) where the per-channel
format moves 375 MB in 213.3 us (1759 GB/s); removing the fold restores 1698
GB/s.

### Weight and scale layout: N32-major beats a fused K-major slab

The routed weights are packed N32-major, `[E][N/32][K/64][lane 64][16]`, and the
K32 shift bytes live in a second tensor, `[E][K/64][N/64][16][8]`.  One K step
of a CTA therefore touches four 1 KB weight blocks `(K/64)*1024` bytes apart (80
KB at K=5120) plus 256 B of shifts `(N/64)*128` away in another allocation.

Interleaving was measured, not assumed: the packer was switched to one slab per
K64 - all N32 weight blocks, then all N64 shift groups - so a CTA's K step is
4 KB + 256 B contiguous and every tile of that expert reads the same slab (the
machine's window at step k becomes one `W+S` slab instead of a 12 MB scatter,
and the shifts share the weight pages).  Output stays bit-identical, so the
comparison is pure layout (E=24, kernel level):

| rows/exp | L1 N64 | L1 N128 | L2 N128 |
| --- | --- | --- | --- |
| 2 | 271.9 -> 278.5 (+2.4%) | 244.5 -> 239.5 (-2.0%) | 132.0 -> 128.3 (-2.8%) |
| 8 | 284.5 -> 291.7 (+2.5%) | 247.6 -> 243.0 (-1.9%) | 135.8 -> 132.2 (-2.7%) |
| 16 | 326.7 -> 330.9 (+1.3%) | 254.7 -> 250.8 (-1.5%) | 144.7 -> 141.7 (-2.1%) |

N128 gains on both layers: its four fragment loads become one contiguous 4 KB
window.  N64 loses: its two 1 KB loads are the only channel-level parallelism it
had, and making them adjacent serialises them.  End to end with both layers
fused the step worsens by 7..10% (474.7/497.4/522.2 us against
444.9/452.8/489.7 at 8/16/32 tokens per rank) because L1 at those row counts is
N64.  So the N32-major weights plus a separate exponent stream stay.

A per-layer split looks attractive on paper - L2 is always N128, so it could
take the fused slab for -2%, L1 keeps N32-major for its N64 schedule - but the
hybrid segfaulted in the accuracy harness and the modelled end-to-end gain is
around 1%, so it is not carried.

### Instruction-level parallelism in the fold: it is the op count, not the schedule

The K step issues six loads (two shift words, four weight words) and the fold
consumes one weight word per N32 block, so the drain can be split: shift words
first, then the weights, and `vmcnt(3)`, fold block 0, `vmcnt(2)`, fold block 1,
... so block 0's fold starts one memory latency before the last load lands.

Measured (kernel level, rows/expert 2..16):

| | N128 L1 | N128 L2 |
| --- | --- | --- |
| MXFP4, split drain | +0.9..1.5% | +0.5..1.3% |
| code4, split drain | -0.4..1.4% | -0.9..2.9% |

So it *hurts* the K32 fold: its table build is long enough that starting the
first fold earlier buys nothing, while the three extra `vmcnt` levels cost.
code4's fold is only permutes, so it does gain.  The kernel therefore keeps one
`vmcnt(0)` drain for MXFP4 and uses the per-block drain for code4 only
(`if constexpr (CODE4)`), which is neutral for MXFP4 and -0.4..2.9% for code4,
bit-identical output.

Three angles have now been measured on the fold - more CTAs per CU (+0.4%, i.e.
no occupancy effect), the shift stream staged in shared memory (+27..125%),
and the drain split for ILP (this table) - and none of them moves MXFP4.  What is
left is the instruction count itself, and the shape that removes it is the
constant table (per-channel 4-bit).


### Appending the shifts to the weights: correct, and exactly neutral

The nibble stream and the K32 shift stream were packed into one buffer per expert
(`[weights N*K/2][shifts N*K/32]`, sub-layouts untouched, signalled by handing
the same tensor in both weight slots) so that the shifts sit directly behind the
weights instead of in a separate 26 MB allocation, and one descriptor can cover
both.  Output is bit-identical (0.9986574554207469 / 0.9986961232476558, 8/8)
and the kernel times are unchanged to the noise floor at every row count:

| rows/exp | N128 L1 | N128 L2 |
| --- | --- | --- |
| 2 | 241.5 -> 241.3 | 129.9 -> 130.1 |
| 8 | 246.0 -> 245.9 | 134.1 -> 134.1 |
| 16 | 256.5 -> 256.5 | 145.5 -> 145.6 |

Which is what the address arithmetic says: the two streams stay `N*K/2` apart
inside the expert, each K step still touches one 1 KB weight block and one 8-byte
shift word, and the 32-bit offsets are identical.  Removing the second
allocation buys nothing measurable, so the packer keeps two tensors.


### Three things borrowed from DeepGEMM's decode_phased, all measured worse

`decode_phased` runs one persistent kernel with whole-grid barriers and takes the
same data direction we do (pull the activations, push the contributions, combine
locally), so its structure is not a shortcut for us - a persistent one-launch
version of this path was already measured at 887..1186 us against 446.  Three of
its concrete details were still worth trying:

| variant | what it changes | measured |
| --- | --- | --- |
| G2 pushes from a shared tile | bf16 tile armed in LDS next to `partial` (4 KB), then 16-byte stores, 16 lanes per 128-column row, rows 4 per wave | **+2%** (450/461/501 against 442/452/488 at 8/16/32) |
| branch-free combine | validity mask in one pass, unrouted slots take weight 0 and borrow the lowest routed row, one 16-byte load per lane instead of four `bfloat162` loads | **+2%** (449/460/500 against 442/452/488) |
| streaming peer traffic | `__builtin_nontemporal_load/store` on the scatter writes and the combine's row traffic | **+1.5..2%** on top of the above |

Why each loses here: the fused push fragments a peer row across the 40
128-column blocks that produce it, while the separate scatter pass gives one
block a whole contiguous 10 KB row; the mask has to be rebuilt for every 8-column
chunk, and `expert / local_experts` is a runtime integer division, so the
"branch-free" form does twice the divisions of the branch it replaces; and the
peer rows are small enough that keeping them in L2 is worth more than streaming
them.  None of the three is carried.


### Staging the K32 shift stream in shared memory: measured three ways, all worse

The shift stream is only 6% of the bytes but it is a dependent load in every K
step, so staging it once per CTA and reading it from LDS looks like an obvious
win.  Three implementations were measured against the same tree and weights
(kernel level, rows/expert 2..16, outputs bit-identical where the arm was
correct):

| variant | N64 L1 | N128 L1 | N128 L2 |
| --- | --- | --- | --- |
| 32 KB static slab | +46% | +121% | +145% |
| dynamic slab, pointer passed into the group | +48% | +125% | +47% |
| dynamic slab, `ds_read_b64` + byte offsets + one-step prefetch | +27..36% | +125% | +50% |

The first row is occupancy (the static array cost the N128 L2 kernel its second
CTA/CU).  The second row was meant to be the pointer/generic-load problem, and
the third removes that guess entirely by using `ds_read_b64` on a dynamic block
whose LDS offset is 0, with the two 8-byte words per lane 128 bytes apart (16
lanes x 2 dwords = all 32 banks, conflict-free) and the next step's word
prefetched before the MMAs.  It is still 27..125% slower, and the N64 offsets
did not even reproduce the values.  The end-to-end step goes 589/599/648 us
against 441/449/488.

So the exponent load is *not* what limits this kernel: with four warps the K loop
is already issue-bound on the fold, and adding LDS traffic (plus a `lgkmcnt`
drain per step) to it only adds pressure.  What the measurements point at instead
is the fold itself, and the way to remove that is a constant table - the
per-channel 4-bit format, which is 4.3..7.0% faster at kernel level and
10..12% end to end.


### Two CTAs per CU on the N128 single-M kernels: measured, not kept

Occupancy of the current 4-bit kernels (VGPR from the compiled asm, 256-thread
CTAs, 65536 registers per CU):

| schedule | VGPR | CTAs/CU |
| --- | --- | --- |
| N128 single-M L1 (MXFP4) | 124 | **2** |
| N128 single-M L2 (MXFP4) | 115 | **2** |
| N128 MT2 L1/L2 (MXFP4) | 162 / 156 | 1 |
| N64 L1/L2 (MXFP4) | 81 / 78 | **3** |
| N128 single-M L1/L2 (code4) | 146 / 143 | 1 |

(The MXFP4 rows are after the software-pipelined rewrite and merged
accumulators below; the A/B table underneath was measured on the earlier
single-buffer kernel.)

The L1 single-M kernel is two registers above the two-CTA limit, so the occupancy
target was made a template parameter and set to two for the single-M
instantiations.  The compiler honours it by spilling 8 bytes (MXFP4), 20 (FP8) and
68-72 (code4) per thread, and the kernel A/B says:

| rows/exp | MXFP4 L1 (128 VGPR, 8 B spill) | code4 L1 (128 VGPR, 68 B spill) | code4 L2 (128 VGPR, 72 B spill) |
| --- | --- | --- | --- |
| 2 | +0.3% | **+21.5%** | **+29.2%** |
| 8 | +0.4% | +21.3% | +28.9% |
| 16 | +0.4% | +20.4% | +26.8% |

So doubling the resident CTAs of the K32 fold kernel changes nothing measurable
(+0.4%): it is not occupancy-limited, it is issue-limited on the fold, which is
also why moving the shift load into shared memory could not help.  And code4's
146 VGPR is load-bearing - squeezing it to 128 spills 68-72 bytes per thread and
costs a fifth of the kernel.  Both are reverted; the schedules stay as they were.

### MXFP4 software pipeline and merged KPAR accumulators

The MXFP4 N64/N128 loops software-pipeline the K steps: the next step's
weight, shift and activation loads are issued before the wait on the current
ones, and the eight folds are interleaved with the MMAs they feed (only two
fold results live instead of all eight).  The wait is a bare
`s_waitcnt vmcnt(0)`: the old `v_mov_b32` token operand lets the register
allocator copy the still-in-flight load register before the wait, which reads
stale data whenever the copy is not coalesced.  The odd tail is predicated
inside the loop so the merge blocks stop copying the accumulators, and the two
K32 halves of a pair accumulate into one set (the interleave leaves ~80
instructions between updates of the same tile).  VGPR falls to 124/115
(N128 single-M L1/L2), 81/78 (N64) and 162/156 (MT2), restoring two/three
CTAs per CU.  Kernel-level L1/L2 times on the slowest rank at 8/16/32/64
tokens are 219.7/120.0, 222.5/121.6, 249.0/132.8 and 371.1/206.5 us for the
single-M schedules; the retuned ladder selects MT2 from 8 (L1) / 9 (L2) rows
per expert, bringing the 8-rank step to 425/429/459/545 us at 8/16/32/64
tokens.


Experiments that were tried and rejected, so they are not repeated:

| experiment | result |
| --- | --- |
| share one shift across the K64 pair | -10% (L1 260 -> 235 us at 12 rows), but the block scale becomes K64 |
| eight warps per CTA | +3.6..11.7% slower, and L2 cannot use it at all (K=2304 is 72 K32 blocks and 72 % 16 != 0) |
| three CTAs per CU (register budget 83) | +16.4% slower |
| force two CTAs per CU at N128 (`launch_bounds(..., 2)`) | no change at 12-16 rows, spills at MT2 |

The warp-count result is worth keeping because the answer is not the obvious one:
eight warps leaves the kernel at 117 VGPR with no spills and the same instruction
count per iteration, and it doubles the resident waves at N128 (4 -> 8, since
130 VGPR only fits one four-warp CTA), yet it is slower.  What it changes is the
CTA granularity - two independent four-warp CTAs become one eight-warp CTA that
has to meet at every LDS phase barrier - and the shared-memory footprint
(`partial[WARPS][16 * 64]`, 16 -> 32 KB per CTA).  Going the other way (capping
the register budget to fit three CTAs) is much worse, so the kernel is limited by
per-warp memory-level parallelism, not by the number of resident warps: the
118-VGPR four-warp point with two CTAs per CU is a local optimum.

K32 granularity therefore costs a fixed ~15% of the 4-bit kernel's achieved
bandwidth on this chip; the only way to avoid it is a coarser block scale, which
is precisely what `GC_MOE_HCU_CODE4=1` does by moving the scale to the output
channel and making the table constant.

`GC_MOE_HCU_CODE4=1` (optional; native defaults to MXFP4) stores the same
stream as per-channel 4-bit codes instead:
one nibble per element holding an E2M1 code point (sign in bit 3) and a single
scale per output channel, which the epilogue applies.  The block scales are gone,
so the kernel's lookup table is a constant - no per-fragment shift to fold and no
exponent stream to load - and the conversion drops from 23 to 15 instructions per
sixteen elements.  The nibble geometry is identical to the MXFP4 one (16 bytes
per lane per (N32, K64) block), so both formats share the tile ladder.

The per-channel clip scale is chosen per output channel to minimise the actual
requantisation error rather than by fitting amax to the largest code point: with
eight E2M1 magnitudes the error-optimal clip sits near two standard deviations
(`amax/k`, k around 10..13 for Gaussian weights) instead of at amax (k = 6).
That is a pack-time search over a dozen candidates and cuts the weight error
about 5x at zero cost in the kernel - same codebook, same table, one scale per
channel either way.

`GC_MOE_HCU_MXFP4=1` (the native default; set `0` to disable) keeps the routed weights in their source MXFP4 form
instead of requantising them to FP8: one E2M1 nibble per element plus the
UE8M0 block scale per 32 K, which halves the weight bytes.  The kernel
converts at load time; the conversion is exact because a power-of-two block
scale only shifts the exponent of the emitted byte, the packer picks one power
of two per output channel so the folded exponent lands in [0, 13], and the
bytes are E5M2 (`bf8`) so a shift of up to 8192x cannot saturate or carry.
A lane loads 16 nibble bytes per (N32, K64) block, covering two
consecutive K32 slices, so the weight request count per K iteration is the
same as FP8 and only the bytes halve.  The tile ladder differs from FP8
because the kernels end up conversion-bound rather than bandwidth-bound: L2
takes N128 from the first routed row, L1 takes N64 below 7 routed rows per
expert (N128 in the narrow band above), and both switch to the MT2 schedule
from 8 (L1) / 9 (L2) routed rows per expert, where one converted weight
fragment feeds two M tiles and the conversion count halves.

### Running the routed experts from SGLang

SGLang reserves a runtime slot for a standalone HCU MoE package: with
`SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe` it does `import megamoe` and calls
`cast_to_fp8_channelwise`, `get_symm_buffer_for_mega_moe` and
`fp8_w8a8_mega_moe` (`sglang/srt/layers/moe/mega_moe.py`).  `integrations/megamoe`
implements that surface on top of this library, so SGLang runs unmodified:

```
SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe
MEGAMOE_HCU_BACKEND=normal
PYTHONPATH=<gc-moe tree>/integrations:$PYTHONPATH
```

The weights arrive as the w8a8 tensors SGLang already builds - E4M3 with one
FP32 scale per output channel - which is also this library's native FP8
contract.  The shim converts them once (cached by tensor identity) to the
per-channel 4-bit code format above and runs the native kernels, so the routed
experts use 4 bits while the surrounding plumbing stays stock.  Two properties
matter in practice: the 4-bit stream halves the routed footprint (a 718 GiB FP8
checkpoint becomes ~360 GiB), and the conversion is a one-off pass per weight
set, not per token.  A kernel-level cross-check against an exact 4-bit
dequantisation reproduces the decode at cos 0.9996, the residual being the
per-token FP8 activation quantisation and the accumulation order.

The library is compiled at first use with `hipcc` from
`impls/hcu/hip/decode.cu` and cached under `~/.cache/gc_moe/hcu`.
`GC_MOE_HIPCC` overrides the compiler and `GC_MOE_HCU_ARCH` overrides the
target (default `gfx938`).

### Matrix-load A staging (`gemm_matload.cuh`)

For experts with many routed rows the N128 kernel stages A through LDS with the
gfx938 matrix-load units instead of register loads: `matrix_load_128x16_b8`
pulls a 16-row x 128-byte slice of the quantized activation from global memory
directly into a double-buffered 4 KB-aligned LDS slab (two 64-byte K halves per
stage), and `ds_read_matrix_trans_format` feeds the MMA fragments from there.
On gfx938 the `s_mov_b32 m0` that sets the descriptor address must be followed by
`s_nop 4` before `ds_read_matrix_trans_format`; without the gap the read uses
the previous `m0` value and the results are wrong and non-deterministic.

The kernel is emitted for two M tile heights: `ROWS=64` (selected from 24 routed
rows per expert, up to 64) and `ROWS=128` (selected above 64 rows, where a
single weight pass covers the whole expert). Kernel-level L1/L2 (E=6,
H=5120, I=2304, one rank): at 64 rows 121/70 us (`ROWS=64`) against 218/125 us
for the pipelined register MT2 kernel; at 128 rows 192/127 us (`ROWS=128`) and
235/134 us (`ROWS=64`) against 426/246 us. End to end on four ranks, 24 experts,
128 tokens per rank, native MXFP4 drops from 928 us (`GC_MOE_HCU_MATLOAD=0`) to
645 us, level with DeepGEMM W4A8 (650 us). Set `GC_MOE_HCU_MATLOAD=0` to disable
the matrix-load schedule.

## Requirements

- Hygon BW1100 (gfx938) with DTK/ROCm, `hipcc`, and `rocm-smi` visible.
- For the native backend, DTK headers with `du_mma.h`/`du_mma.hpp`, `hipcc`
  and the HIP runtime.  No DeepGEMM wheel is needed.
- For the DeepGEMM backend, a gfx938 DeepGEMM wheel whose
  `deepgemm.mega.SymmBuffer` accepts `mode="w4a8"`.
- PyTorch with HIP backend (`torch.version.hip` is set).

Install the gfx938 DeepGEMM wheel for the optional `deepgemm` backend:

```bash
python -m pip install --force-reinstall --no-deps /path/to/deepgemm-*-gfx938.whl
```

Alternatively, point `GC_MOE_HCU_DEEPGEMM` at an extracted/installed
DeepGEMM tree:

```bash
export GC_MOE_HCU_DEEPGEMM=/path/to/deepgemm-gfx938
```

## Build and test

```bash
bash build.sh
python -m pip install dist/*.whl

# Quick 8-expert smoke, DeepGEMM backend
bash scripts/run_hcu.sh test --deepgemm --experts 8 --capacity 64 --tokens 0 1 8 32 64

# Same geometry with the native HIP FP8 + IPC backend
bash scripts/run_hcu.sh test --native --experts 8 --capacity 64 --tokens 0 1 8 32 64

# Full dsv4.1-flash geometry (EP8, 384 experts)
bash scripts/run_hcu.sh test --deepgemm --model dsv4.1-flash --capacity 64
bash scripts/run_hcu.sh test --native --model dsv4.1-flash --capacity 64

# 192-expert geometry with grouped FP8 K128 routed weights (native)
bash scripts/run_hcu.sh test --native --model dsv4.1-flash-192 --capacity 64 \
  --routed-fp8-group 128
bash scripts/run_hcu.sh bench --native --model dsv4.1-flash-192 --capacity 64 \
  --routed-fp8-group 128

# 192-expert per-channel FP8 (matches DeepGEMM W8A8 quantization granularity)
bash scripts/run_hcu.sh test --native --model dsv4.1-flash-192 --capacity 64
bash scripts/run_hcu.sh bench --native --model dsv4.1-flash-192 --capacity 64

# Fused BF16 shared expert
bash scripts/run_hcu.sh test --native --shared --experts 8

# Benchmarks
bash scripts/run_hcu.sh bench --deepgemm --experts 8
bash scripts/run_hcu.sh bench --native --experts 8
```

The accuracy test compares against a PyTorch reference built from the same
MXFP4 source, the same signed INT4 weight quantization and the same INT8
activation quantization as the reference GEMMs.  The native FP8 path uses
per-channel FP8 weights and per-token FP8 activations, so its comparison is a
numerical equivalence check rather than bit equality.

## Workspace usage

```python
from gc_moe import (
    get_symm_buffer_for_gc_moe_hcu,
    hcu_fp4_fp4_gc_moe,
    transform_weights_for_gc_moe_hcu,
)

# Select first; both the packer and the workspace read this.
# Default: native MXFP4 K32 (GC_MOE_HCU_BACKEND=native, GC_MOE_HCU_MXFP4=1).
# export GC_MOE_HCU_BACKEND=deepgemm   # optional

packed_l1, packed_l2 = transform_weights_for_gc_moe_hcu(
    (l1_weight, l1_scale), (l2_weight, l2_scale),
    routed_precision='fp4_fp4')

workspace = get_symm_buffer_for_gc_moe_hcu(
    group, num_experts, capacity, topk, hidden, intermediate,
    routed_precision='fp4_fp4')

# BF16 staging; the native kernel quantizes activations internally.
workspace.x[:tokens].copy_(x[:tokens])
workspace.topk_idx[:tokens].copy_(topk_idx[:tokens])
workspace.topk_weights[:tokens].copy_(topk_weights[:tokens])

out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device='cuda')
hcu_fp4_fp4_gc_moe(out, packed_l1, packed_l2, workspace,
                   activation_clamp=10.0, num_tokens_bound=capacity)
```

All ranks must call decode in the same order.  The native backend uses HIP IPC
buffers, device epoch flags and device-built route tables for publish,
dispatch and contribution readiness; there is no host read-back or host
barrier on the decode path.  Graph capture is not supported yet.  The
shared-expert path dequantizes E4M3 weights once per weight pointer and runs
BF16 GEMMs on the same stream.

## Validated results

Measured on 8x BW1100 (gfx938) with DTK 25.10.  DeepGEMM results use the
gfx938 wheel `2.1.0+das.dtk26041.cef5180`; the older `2.1.0+dtk2604` wheel
predates W4A8.

| Backend | Check | Result |
| --- | --- | --- |
| DeepGEMM | 384-expert EP8 accuracy | 8/8 ranks at 0/1/8/32/64 tokens; cosine 0.9965-0.9992; max_abs <= 5.6e-3 |
| DeepGEMM | 384-expert latency | 320 / 845 / 1137 / 1239 us at 1 / 8 / 32 / 64 tokens |
| DeepGEMM W4A8 | 192-expert EP8 accuracy | 8/8 ranks at 8/64 tokens; cosine 0.99977-0.99978; max_abs <= 7.3e-4 |
| DeepGEMM W4A8 | 192-expert latency | 630 / 629 / 629 / 624 us at 8 / 16 / 32 / 64 tokens (unified flow) |
| Native FP8+IPC | 384-expert EP8 accuracy | 8/8 ranks; cosine 0.9986-0.9987; max_abs <= 1.5e-3 |
| Native FP8+IPC | Fused BF16 shared expert, 8 experts | 8/8 ranks; cosine >= 0.99932 |
| Native FP8+IPC | 8-expert latency | 0.28 / 0.32 / 0.84 / 1.61 ms at 1 / 8 / 32 / 64 tokens |
| Native FP8+IPC | 384-expert latency | 0.37 / 1.26 / 1.81 / 1.88 ms at 1 / 8 / 32 / 64 tokens |
| Native grouped FP8 K128 | 192-expert EP8 accuracy | 8/8 ranks; cosine 0.9986-0.9987; max_abs <= 1.8e-3 |
| Native grouped FP8 K128 | 192-expert latency | 0.50 / 1.11 / 1.18 / 1.74 ms at 1 / 8 / 32 / 64 tokens |

The native FP8 GEMM now streams tiled 16x32 FP8 weights with double-buffered K
prefetch, an expert-major CTA order and the low-register 1Mx2N variant for
large EP groups.  Route metadata and the owner-side combine no longer touch
padded ids or the full contribution buffer.  Native MXFP4 is the default
backend; DeepGEMM is the optional alternative.  The benchmark excludes the optional expert-statistics gather
(it passes `stats=None`).

DeepGEMM exposes both W4A8 (signed INT4 weights with one FP32 scale per output
channel, INT8 activations with one FP32 scale per token) and W8A8 (FP8 E4M3
weights with one FP32 scale per output channel, FP8 E4M3 activations with one
FP32 scale per token).  In the installed wheel the W4A8 mode runs the unified
multi-kernel flow (`decode=0`), while the fused decode-phased kernel is
W8A8-only; that is why W4A8 is slower than W8A8 phased at 8-32 tokens despite
its smaller weight stream.  The W8A8 path is the format-aligned comparison for
native per-channel FP8:

| 192-expert FP8 path | cosine | latency |
| --- | --- | --- |
| DeepGEMM W8A8 | 0.99873-0.99874 | 0.196 / 0.507 / 0.510 / 0.650 ms |
| Native per-channel FP8 | 0.99864-0.99870 | 0.34 / 0.97 / 1.04 / 1.52 ms |
| Native grouped FP8 K128 | 0.99862-0.99871 | 0.50 / 1.11 / 1.18 / 1.74 ms |

Aligning the quantization granularity reduces the native gap from about
2.2-2.7x (grouped K128) to 1.7-2.4x.  The remaining difference is kernel
fusion and M-tile weight reuse: DeepGEMM runs the W8A8 dispatch, GEMM, SwiGLU,
quantization and combine in its fused decode-phased kernel.