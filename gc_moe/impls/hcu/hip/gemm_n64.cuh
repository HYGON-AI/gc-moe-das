// N64 register-direct FP8 GEMM on the pair-adjacent N32 packing.
//
// A CTA covers two consecutive N32 weight blocks (64 output columns).  The
// blocks are adjacent in the expert buffer and each keeps the
// [K32][lane 64][2 x N16][8B] order, so a warp reads it as a fully
// coalesced 1 KB 16-byte-vector stream; KPAR walks that block's K range
// contiguously.  The two streams of a CTA are the two adjacent blocks.
//
// Eight independent du_mma chains per warp (4 N16 tiles x KPAR2).
template <bool FUSE_L1, int WARPS, int KPAR, bool SCATTER = false,
          bool MXFP4 = false, bool CODE4 = false>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_n64_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp,
        // Used only when SCATTER: write each down row straight into the
        // source rank's contribution buffer instead of the local route buffer.
        __hip_bfloat16* const* peers, const int32_t* route_src,
        const int32_t* route_token, const int32_t* route_slot,
        int owner, int capacity, int topk,
        // Used only when MXFP4: per (K32 block, output column) exponent shift;
        // the per-channel E8M0 scale bytes ride behind `w_scale`.
        const unsigned char* w_expo) {
    const unsigned char* w_chan =
        MXFP4 ? reinterpret_cast<const unsigned char*>(w_scale) : nullptr;
    auto wscale = [&](int64_t idx) -> float {
        if constexpr (MXFP4) return hcu_chan_scale(w_chan + idx);
        else return w_scale[idx];
    };
    const int e = blockIdx.y;
    const int g = blockIdx.x;
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) >> 4;
#if !HCU_BUF_LOAD
    const int nt32 = N >> 5;
#endif
    const int ktiles = K >> 5;
    const int ktpairs = ktiles >> 1;   // K64 blocks (MXFP4 packing)
    const int64_t n64 = N >> 6;        // N64 column groups (MXFP4 packing)
    // L2 interleaves the four warps in WARPS*KPAR groups so the concurrent
    // reads form one compact HBM window; L1 keeps contiguous K ranges.
    constexpr bool KINTER = !FUSE_L1;
    const int kiters = ktiles / (WARPS * KPAR);
    const int kbase0 = KINTER ? warp * KPAR : warp * (ktiles / WARPS);
    constexpr int kstep = KINTER ? WARPS * KPAR : KPAR;
#if HCU_BUF_LOAD
    const hcu_i32x4 res_a = hcu_make_buffer(x);
    // 4-bit experts store N*K/2 bytes, one byte per weight otherwise.
    const hcu_i32x4 res_b = hcu_make_buffer(
        w + (int64_t)e * ((MXFP4 || CODE4) ? (int64_t)N * K / 2
                                           : (int64_t)N * K));
    const hcu_i32x4 res_c =
        hcu_make_buffer(MXFP4 ? (const void*)(w_expo +
            (int64_t)e * ktpairs * n64 * 128)
                              : nullptr);
#else
    // MXFP4 stream bases.  Everything except the K64 index is invariant across
    // the K loop, and that index is wave uniform, so each iteration adds a
    // scalar delta to a per-lane 64-bit base instead of rebuilding the address
    // with 64-bit vector arithmetic.
    const unsigned char* const wlane =
        reinterpret_cast<const unsigned char*>(w) +
        ((int64_t)e * nt32 + (g << 1)) * ktpairs * 1024 + (int64_t)lane * 16;
    const unsigned char* const xlane =
        MXFP4 ? w_expo + (int64_t)e * ktpairs * n64 * 128 + (int64_t)g * 128 +
                    (int64_t)(lane & 15) * 8
              : nullptr;
#endif
    __shared__ float partial[WARPS][16 * 64];

    for (int m0 = 0; m0 < mtiles; ++m0) {
#if HCU_BUF_LOAD
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[KPAR][4]{};

        int kbase = kbase0;
#if !HCU_BUF_LOAD
        int arow = row0 + frag_row;
        if (arow >= end) arow = end - 1;
        const __hip_fp8_e4m3* ap =
            x + (int64_t)arow * K + (int64_t)kbase0 * 32 + frag_col;
        const unsigned char* w0p = wlane + (int64_t)(kbase0 >> 1) * 1024;
        const unsigned char* w1p = w0p + (int64_t)ktpairs * 1024;
        const unsigned char* xp =
            MXFP4 ? xlane + (int64_t)(kbase0 >> 1) * n64 * 128 : nullptr;
#endif
#if HCU_BUF_LOAD
        if constexpr (MXFP4) {
            // Software-pipelined MXFP4 K loop (same shape as gemm_n128.cuh):
            // next-iteration loads overlap the current fold/MMA step and the
            // four folds are interleaved with the MMAs they feed.
            static_assert(KPAR == 2, "4-bit weights need KPAR == 2");
            uint4 raw[2][2];
            uint2 exb[2];
            uint2 ab[2][KPAR];
            auto load_stage = [&](auto tag, int kg) {
                constexpr int B = decltype(tag)::value;
                const int kb = kbase0 + kg * kstep;
#pragma unroll
                for (int j = 0; j < KPAR; ++j) {
                    int row = row0 + frag_row;
                    if (row >= end) row = end - 1;
                    const int kt = kb + j;
                    const uint32_t aoff = (uint32_t)(
                        (int64_t)row * K + kt * 32 + frag_col);
                    hcu_buf_load8(ab[B][j], res_a, aoff);
                }
                const uint32_t ktp = (uint32_t)(kb >> 1);
                const uint32_t boff = (uint32_t)((g << 1) * ktpairs * 1024) +
                                      ktp * 1024 + (uint32_t)lane * 16;
                const uint32_t bstride = (uint32_t)(ktpairs * 1024);
                hcu_buf_load16(raw[B][0], res_b, boff);
                hcu_buf_load16(raw[B][1], res_b, boff + bstride);
                const uint32_t xoff =
                    (uint32_t)(g * 128) + (uint32_t)(lane & 15) * 8 +
                    ktp * (uint32_t)(n64 * 128);
                hcu_buf_load8(exb[B], res_c, xoff);
            };
            auto fold = [&](auto tag, int j, int s) -> uint4 {
                constexpr int B = decltype(tag)::value;
                const uint4 w4 = raw[B][s];
                const uint2 w2 = (j == 0) ? make_uint2(w4.x, w4.y)
                                          : make_uint2(w4.z, w4.w);
                const unsigned word = (j == 0) ? exb[B].x : exb[B].y;
                return hcu_fp4x16_to_fp8x16(w2, word >> (16 * s));
            };
            auto mma_tiles = [&](auto tag, int j, int s, const uint4& bv) {
                constexpr int B = decltype(tag)::value;
                DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                           row_major> af;
                *reinterpret_cast<uint2*>(af.x) = ab[B][j];
                const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                     make_uint2(bv.z, bv.w)};
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    DUFragment<matrix_b, 16, 16, 32,
                               typename hcu_b_fragment<true>::type,
                               col_major> bfr;
                    *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                    const int tile = s * 2 + t;
                    const auto old = acc[j][tile];
                    du_mma_sync(acc[j][tile], af, bfr, old);
                }
            };
            auto compute = [&](auto tag) {
                uint4 bprev = fold(tag, 0, 0);
                int pj = 0;
                int ps = 0;
#pragma unroll
                for (int k = 1; k < KPAR * 2; ++k) {
                    const int j = k >> 1;
                    const int s = k & 1;
                    const uint4 bnext = fold(tag, j, s);
                    mma_tiles(tag, pj, ps, bprev);
                    bprev = bnext;
                    pj = j;
                    ps = s;
                }
                mma_tiles(tag, pj, ps, bprev);
            };
            // Drain the current stage first, then issue the next stage so its
            // loads overlap the whole current fold/MMA step.  A full vmcnt(0)
            // is used because partial counts assume in-order completion.
            auto step_pf = [&](int kg, auto cur_tag, auto nxt_tag) {
                constexpr int CUR = decltype(cur_tag)::value;
                hcu_buf_wait_all();
                load_stage(nxt_tag, kg + 1);
                compute(cur_tag);
            };
            load_stage(hcu_buf_idx<0>{}, 0);
            int kg = 0;
            for (; kg + 2 < kiters; kg += 2) {
                step_pf(kg, hcu_buf_idx<0>{}, hcu_buf_idx<1>{});
                step_pf(kg + 1, hcu_buf_idx<1>{}, hcu_buf_idx<0>{});
            }
            if (kg + 1 < kiters) {
                hcu_buf_wait_all();
                load_stage(hcu_buf_idx<1>{}, kg + 1);
                compute(hcu_buf_idx<0>{});
                hcu_buf_wait_all();
                compute(hcu_buf_idx<1>{});
            } else if (kg < kiters) {
                hcu_buf_wait_all();
                compute(hcu_buf_idx<0>{});
            }
        } else
#endif
        {
        for (int kg = 0; kg < kiters; ++kg, kbase += kstep) {
            uint4 b[KPAR][2];
            uint2 a[KPAR];
#if HCU_BUF_LOAD
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                int row = row0 + frag_row;
                if (row >= end) row = end - 1;
                const int kt = kbase + j;
                const uint32_t aoff =
                    (uint32_t)((int64_t)row * K + kt * 32 + frag_col);
                hcu_buf_load8(a[j], res_a, aoff);
            }
            if constexpr (MXFP4 || CODE4) {
                const uint32_t ktp = (uint32_t)(kbase >> 1);
                const uint32_t boff = (uint32_t)((g << 1) * ktpairs * 1024) +
                                      ktp * 1024 + (uint32_t)lane * 16;
                const uint32_t bstride = (uint32_t)(ktpairs * 1024);
                uint4 raw0, raw1;
                hcu_buf_load16(raw0, res_b, boff);
                hcu_buf_load16(raw1, res_b, boff + bstride);
                uint2 ex;
                if constexpr (MXFP4) {
                    const uint32_t xoff =
                        (uint32_t)(g * 128) + (uint32_t)(lane & 15) * 8 +
                        ktp * (uint32_t)(n64 * 128);
                    hcu_buf_load8(ex, res_c, xoff);
                }
                hcu_buf_wait0(raw0.x);
                if constexpr (CODE4) {
                    b[0][0] = hcu_code4x16_to_fp8x16(make_uint2(raw0.x, raw0.y));
                    b[0][1] = hcu_code4x16_to_fp8x16(make_uint2(raw1.x, raw1.y));
                    b[1][0] = hcu_code4x16_to_fp8x16(make_uint2(raw0.z, raw0.w));
                    b[1][1] = hcu_code4x16_to_fp8x16(make_uint2(raw1.z, raw1.w));
                } else {
                    b[0][0] = hcu_fp4x16_to_fp8x16(
                        make_uint2(raw0.x, raw0.y), ex.x);
                    b[0][1] = hcu_fp4x16_to_fp8x16(
                        make_uint2(raw1.x, raw1.y), ex.x >> 16);
                    b[1][0] = hcu_fp4x16_to_fp8x16(
                        make_uint2(raw0.z, raw0.w), ex.y);
                    b[1][1] = hcu_fp4x16_to_fp8x16(
                        make_uint2(raw1.z, raw1.w), ex.y >> 16);
                }
            } else {
                const uint32_t blk0 = (uint32_t)((g << 1) * ktiles * 1024);
                const uint32_t blk1 = blk0 + (uint32_t)(ktiles * 1024);
#pragma unroll
                for (int j = 0; j < KPAR; ++j) {
                    const int kt = kbase + j;
                    const uint32_t boff = blk0 + (uint32_t)(kt * 1024) +
                                          (uint32_t)lane * 16;
                    hcu_buf_load16(b[j][0], res_b, boff);
                    hcu_buf_load16(b[j][1], res_b, boff + (blk1 - blk0));
                }
            }
#else
            if constexpr (MXFP4 || CODE4) {
                // KPAR fragments are two consecutive K32 blocks, so one
                // 16-byte load per N32 block covers both.
                static_assert(KPAR == 2, "4-bit weights need KPAR == 2");
                const uint4 w0 = *reinterpret_cast<const uint4*>(w0p);
                const uint4 w1 = *reinterpret_cast<const uint4*>(w1p);
                if constexpr (CODE4) {
                    // Per-channel 4-bit codes: constant table, channel scale in
                    // the epilogue, no exponent stream at all.
                    b[0][0] = hcu_code4x16_to_fp8x16(make_uint2(w0.x, w0.y));
                    b[0][1] = hcu_code4x16_to_fp8x16(make_uint2(w1.x, w1.y));
                    b[1][0] = hcu_code4x16_to_fp8x16(make_uint2(w0.z, w0.w));
                    b[1][1] = hcu_code4x16_to_fp8x16(make_uint2(w1.z, w1.w));
                } else {
                    // ex.x = the four shifts of K32 half 0 (N32 block 0 tile 0/1
                    // then block 1 tile 0/1), ex.y = the same for half 1.  The
                    // two shifts a fragment needs are adjacent, so the low/high
                    // 16 bits are handed over as they are - the broadcast permute
                    // only reads bytes 0 and 1.
                    const uint2 ex = *reinterpret_cast<const uint2*>(xp);
                    b[0][0] = hcu_fp4x16_to_fp8x16(
                        make_uint2(w0.x, w0.y), ex.x);
                    b[0][1] = hcu_fp4x16_to_fp8x16(
                        make_uint2(w1.x, w1.y), ex.x >> 16);
                    b[1][0] = hcu_fp4x16_to_fp8x16(
                        make_uint2(w0.z, w0.w), ex.y);
                    b[1][1] = hcu_fp4x16_to_fp8x16(
                        make_uint2(w1.z, w1.w), ex.y >> 16);
                }
#pragma unroll
                for (int j = 0; j < KPAR; ++j) {
                    a[j] = *reinterpret_cast<const uint2*>(ap + j * 32);
                }
            } else {
#pragma unroll
                for (int j = 0; j < KPAR; ++j) {
                    int row = row0 + frag_row;
                    if (row >= end) row = end - 1;
                    const int kt = kbase + j;
                    a[j] = *reinterpret_cast<const uint2*>(
                        x + (int64_t)row * K + kt * 32 + frag_col);
                    const int64_t base0 =
                        ((((int64_t)e * nt32 + (g << 1)) * ktiles + kt) * 64 +
                         lane) * 16;
                    const int64_t base1 =
                        ((((int64_t)e * nt32 + ((g << 1) | 1)) * ktiles + kt) *
                         64 + lane) * 16;
                    b[j][0] = *reinterpret_cast<const uint4*>(w + base0);
                    b[j][1] = *reinterpret_cast<const uint4*>(w + base1);
                }
            }
#endif
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
#if HCU_BUF_LOAD
                if (j == 0) {
                    hcu_buf_wait3(b[0][0].x);
                } else {
                    hcu_buf_wait0(b[j][0].x);
                }
#endif
                DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                           row_major> af;
                *reinterpret_cast<uint2*>(af.x) = a[j];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const uint4 bv = b[j][s];
                    const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                         make_uint2(bv.z, bv.w)};
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        DUFragment<matrix_b, 16, 16, 32,
                                   typename hcu_b_fragment<
                                       MXFP4 || CODE4>::type,
                                   col_major> bfr;
                        *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                        const int tile = s * 2 + t;
                        const auto old = acc[j][tile];
                        du_mma_sync(acc[j][tile], af, bfr, old);
                    }
                }
            }
#if !HCU_BUF_LOAD
            ap += kstep * 32;
            w0p += (kstep >> 1) * 1024;
            w1p += (kstep >> 1) * 1024;
            if constexpr (MXFP4) xp += (kstep >> 1) * 2 * N;
#endif
        }
        }

#pragma unroll
        for (int j = 1; j < KPAR; ++j) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[0][t].x[q] += acc[j][t].x[q];
            }
        }

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            du_store_matrix_sync(partial[warp] + t * 16, acc[0][t], 64,
                                 mem_row_major);
        }
        hcu_workgroup_barrier();

        if constexpr (FUSE_L1) {
            const int mid_cols = N >> 1;
            for (int idx = warp * 64 + lane; idx < 16 * 32;
                 idx += 64 * WARPS) {
                const int r = idx >> 5;
                const int o = idx & 31;
                const int tile = o >> 3;
                const int cc = o & 7;
                const int row = row0 + r;
                if (row < end) {
                    float gate = 0.0f;
                    float up = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) {
                        gate += partial[w][r * 64 + tile * 16 + cc];
                        up += partial[w][r * 64 + tile * 16 + 8 + cc];
                    }
                    const float xs = x_scale[row];
                    const int64_t sbase =
                        (int64_t)e * N + g * 64 + tile * 16;
                    gate *= xs * wscale(sbase + cc);
                    up *= xs * wscale(sbase + 8 + cc);
                    gate = fminf(gate, clamp);
                    up = fmaxf(-clamp, fminf(clamp, up));
                    const float value = (gate / (1.0f + expf(-gate))) * up;
                    out[(int64_t)row * mid_cols + g * 32 + o] =
                        __float2bfloat16(value);
                }
            }
        } else {
            for (int idx = warp * 64 + lane; idx < 16 * 64;
                 idx += 64 * WARPS) {
                const int r = idx >> 6;
                const int c = idx & 63;
                const int row = row0 + r;
                if (row < end) {
                    float value = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w)
                        value += partial[w][r * 64 + c];
                    const int col = g * 64 + c;
                    value *= x_scale[row] *
                             wscale((int64_t)e * N + col);
                    if constexpr (SCATTER) {
                        __hip_bfloat16* dst =
                            peers[route_src[row]] +
                            (((int64_t)owner * capacity +
                              route_token[row]) * topk + route_slot[row]) *
                                N + col;
                        *dst = __float2bfloat16(value);
                    } else {
                        out[(int64_t)row * N + col] =
                            __float2bfloat16(value);
                    }
                }
            }
        }
        hcu_workgroup_barrier();
    }
}

template <bool FUSE_L1, int WARPS, int KPAR, bool SCATTER = false,
          bool MXFP4 = false, bool CODE4 = false>
static int hcu_fp8_gemm_n64_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream,
        __hip_bfloat16* const* peers = nullptr,
        const int32_t* route_src = nullptr,
        const int32_t* route_token = nullptr,
        const int32_t* route_slot = nullptr, int owner = 0, int capacity = 0,
        int topk = 0, const unsigned char* w_expo = nullptr) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 63)) return 2;
    if (((k >> 5) % (WARPS * KPAR)) != 0) return 2;
#if HCU_BUF_LOAD
    if constexpr (MXFP4 || CODE4) {
        // 32-bit offen offsets: one expert's stream must fit 4 GiB.
        if ((int64_t)k * n / 2 >= (int64_t)1 << 32) return 2;
    }
#endif
    if constexpr (MXFP4 || CODE4) {
        // The paired packing needs an even number of K32 blocks per expert.
        if ((k & 63) || (k >> 5) < WARPS * KPAR) return 2;
    }
    const dim3 grid(n / 64, experts);
    hcu_fp8_gemm_n64_kernel<FUSE_L1, WARPS, KPAR, SCATTER, MXFP4, CODE4>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp,
            peers, route_src, route_token, route_slot, owner, capacity, topk,
            w_expo);
    return (int)hipGetLastError();
}

#define HCU_REG_N64_WRAP(NAME, WARPS, KPAR)                                   \
    extern "C" int hcu_gemm_l1_##NAME(                                    \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n, float clamp,     \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_n64_launch<true, WARPS, KPAR>(                \
            x, xs, w, ws, off, out, e, k, n, clamp, stream);                  \
    }                                                                         \
    extern "C" int hcu_gemm_l2_##NAME(                                   \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n,                  \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_n64_launch<false, WARPS, KPAR>(               \
            x, xs, w, ws, off, out, e, k, n, 0.0f, stream);                   \
    }

HCU_REG_N64_WRAP(n64, 4, 2)

// L2 variant whose epilogue writes the down rows straight into the source
// rank's contribution buffer: no route buffer, no scatter kernel.
extern "C" int hcu_gemm_l2_n64_scatter(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream, void* peers, const void* route_src,
        const void* route_token, const void* route_slot, int owner,
        int capacity, int topk) {
    return hcu_fp8_gemm_n64_launch<false, 4, 2, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream,
        (__hip_bfloat16* const*)peers, (const int32_t*)route_src,
        (const int32_t*)route_token, (const int32_t*)route_slot, owner,
        capacity, topk);
}

// MXFP4 entries: the weight pointer is a nibble stream (half the bytes) and
// ``wx`` carries the per (K32 block, output column) exponent shifts.  Order:
// (x, x_scale, weight nibbles, exponent shifts, channel scale, offsets, out).
extern "C" int hcu_gemm_l1_n64_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    return hcu_fp8_gemm_n64_launch<true, 4, 2, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream,
        nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
        (const unsigned char*)wx);
}

extern "C" int hcu_gemm_l2_n64_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n64_launch<false, 4, 2, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream,
        nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
        (const unsigned char*)wx);
}

extern "C" int hcu_gemm_l2_n64_mxfp4_scatter(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream, void* peers, const void* route_src,
        const void* route_token, const void* route_slot, int owner,
        int capacity, int topk) {
    return hcu_fp8_gemm_n64_launch<false, 4, 2, true, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream,
        (__hip_bfloat16* const*)peers, (const int32_t*)route_src,
        (const int32_t*)route_token, (const int32_t*)route_slot, owner,
        capacity, topk, (const unsigned char*)wx);
}

// Per-channel 4-bit entries: the weight pointer is the nibble stream and the
// single scale per output channel rides in ``ws``, so the signature matches the
// FP8 one.
extern "C" int hcu_gemm_l1_n64_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n64_launch<true, 4, 2, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n64_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n64_launch<false, 4, 2, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l2_n64_code4_scatter(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream, void* peers, const void* route_src,
        const void* route_token, const void* route_slot, int owner,
        int capacity, int topk) {
    return hcu_fp8_gemm_n64_launch<false, 4, 2, true, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream,
        (__hip_bfloat16* const*)peers, (const int32_t*)route_src,
        (const int32_t*)route_token, (const int32_t*)route_slot, owner,
        capacity, topk);
}
