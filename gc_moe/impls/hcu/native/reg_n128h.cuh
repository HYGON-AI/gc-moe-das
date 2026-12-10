// N128 L1 hybrid: per-expert MT2/MT3 grouping.
//
// A CTA covers four adjacent N32 blocks (8 N16 tiles, 128 columns).  Groups
// of three M tiles use the KPAR1 MT3 schedule (one B read for three tiles),
// the trailing one/two-tile group keeps KPAR2 MT2.  This replaces the N96
// high-row kernel and matches the L2 N128 layout.
template <int WARPS, int PHASES, int KPAR, int MTMAX>
__device__ __forceinline__ void hcu_n128_group(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        __hip_bfloat16* out, int K, int N, float clamp,
        int e, int g, int warp, int lane, int start, int end,
        int ktiles, int k_per, int k0, int64_t block_stride,
        int m0, int nm, float (*partial)[16 * 64],
        hcu_i32x4 res_a, hcu_i32x4 res_b) {
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
#if !HCU_BUF_LOAD
    const int nt32 = N >> 5;
#endif
    const int row00 = start + (m0 << 4);
    DUFragment<accumulator, 16, 16, 32, float> acc[KPAR][MTMAX][8]{};

    for (int i = 0; i < k_per; i += KPAR) {
        uint4 b[KPAR][4];
        uint2 a[KPAR][MTMAX];
#if HCU_BUF_LOAD
        const uint32_t blk =
            (uint32_t)(g * 4 * ktiles * 1024) + (uint32_t)lane * 16;
        const uint32_t bstride = (uint32_t)block_stride;
#pragma unroll
        for (int j = 0; j < KPAR; ++j) {
            const int kt = k0 + i + j;
            const uint32_t boff = blk + (uint32_t)(kt * 1024);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                hcu_buf_load16(b[j][s], res_b, boff + s * bstride);
            }
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (m < nm) {
                    int row = row00 + m * 16 + frag_row;
                    if (row >= end) row = end - 1;
                    const uint32_t aoff =
                        (uint32_t)((int64_t)row * K + kt * 32 + frag_col);
                    hcu_buf_load8(a[j][m], res_a, aoff);
                }
            }
        }
        hcu_buf_wait0(b[0][0].x);
#else
#pragma unroll
        for (int j = 0; j < KPAR; ++j) {
            const int kt = k0 + i + j;
            const int64_t base =
                ((((int64_t)e * nt32 + g * 4) * ktiles + kt) * 64 + lane) * 16;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                b[j][s] = *reinterpret_cast<const uint4*>(
                    w + base + s * block_stride);
            }
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (m < nm) {
                    int row = row00 + m * 16 + frag_row;
                    if (row >= end) row = end - 1;
                    a[j][m] = *reinterpret_cast<const uint2*>(
                        x + (int64_t)row * K + kt * 32 + frag_col);
                }
            }
        }
#endif
#pragma unroll
        for (int j = 0; j < KPAR; ++j) {
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (m < nm) {
                    DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                               row_major> af;
                    *reinterpret_cast<uint2*>(af.x) = a[j][m];
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint4 bv = b[j][s];
                        const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                             make_uint2(bv.z, bv.w)};
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            DUFragment<matrix_b, 16, 16, 32,
                                       __hip_fp8_e4m3, col_major> bfr;
                            *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                            const int tile = s * 2 + t;
                            const auto old = acc[j][m][tile];
                            du_mma_sync(acc[j][m][tile], af, bfr, old);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 1; j < KPAR; ++j) {
#pragma unroll
        for (int m = 0; m < MTMAX; ++m) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[0][m][t].x[q] += acc[j][m][t].x[q];
            }
        }
    }

    for (int m = 0; m < MTMAX; ++m) {
        if (m < nm) {
            const int row0 = row00 + m * 16;
            for (int ph = 0; ph < PHASES; ++ph) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = ph * 4 + u;
                    du_store_matrix_sync(partial[warp] + u * 16,
                                         acc[0][m][t], 4 * 16, mem_row_major);
                }
                hcu_workgroup_barrier();

                const int mid_cols = N >> 1;
                constexpr int kCols = 4 * 8;
                for (int idx = warp * 64 + lane; idx < 16 * kCols;
                     idx += 64 * WARPS) {
                    const int r = idx / kCols;
                    const int o = idx - r * kCols;
                    const int u = o >> 3;
                    const int cc = o & 7;
                    const int tile = ph * 4 + u;
                    const int row = row0 + r;
                    if (row < end) {
                        float gate = 0.0f;
                        float up = 0.0f;
#pragma unroll
                        for (int w2 = 0; w2 < WARPS; ++w2) {
                            gate += partial[w2][r * 64 + u * 16 + cc];
                            up += partial[w2][r * 64 + u * 16 + 8 + cc];
                        }
                        const float xs = x_scale[row];
                        const int64_t sbase =
                            (int64_t)e * N + g * 128 + tile * 16;
                        gate *= xs * w_scale[sbase + cc];
                        up *= xs * w_scale[sbase + 8 + cc];
                        gate = fminf(gate, clamp);
                        up = fmaxf(-clamp, fminf(clamp, up));
                        const float value =
                            (gate / (1.0f + expf(-gate))) * up;
                        out[(int64_t)row * mid_cols + g * 64 +
                            tile * 8 + cc] = __float2bfloat16(value);
                    }
                }
                hcu_workgroup_barrier();
            }
        }
    }
}

template <int WARPS, bool USE_MT3>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_reg_n128h_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp) {
    constexpr int PHASES = 2;
    const int e = blockIdx.y;
    const int g = blockIdx.x;
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;
    const int ktiles = K >> 5;
    const int k_per = ktiles / WARPS;
    const int k0 = warp * k_per;
    const int64_t block_stride = (int64_t)ktiles * 1024;
    const hcu_i32x4 res_a = hcu_make_buffer(x);
    const hcu_i32x4 res_b =
        hcu_make_buffer(w + (int64_t)e * ((int64_t)N * K));
    __shared__ float partial[WARPS][16 * 64];

    for (int m0 = 0; m0 < mtiles; ) {
        const int remaining = mtiles - m0;
        if constexpr (USE_MT3) {
            if (remaining >= 3) {
                hcu_n128_group<WARPS, PHASES, 1, 3>(
                    x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp,
                    lane, start, end, ktiles, k_per, k0, block_stride, m0, 3,
                    partial, res_a, res_b);
                m0 += 3;
            } else {
                hcu_n128_group<WARPS, PHASES, 2, 2>(
                    x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp,
                    lane, start, end, ktiles, k_per, k0, block_stride, m0,
                    remaining, partial, res_a, res_b);
                m0 += remaining;
            }
        } else {
            const int nm = (remaining < 2) ? remaining : 2;
            hcu_n128_group<WARPS, PHASES, 2, 2>(
                x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp, lane,
                start, end, ktiles, k_per, k0, block_stride, m0, nm,
                partial, res_a, res_b);
            m0 += nm;
        }
    }
}

template <int WARPS, bool USE_MT3>
static int hcu_fp8_gemm_reg_n128h_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 127)) return 2;
    if (((k >> 5) % (WARPS * 2)) != 0) return 2;
    const dim3 grid(n / 128, experts);
    hcu_fp8_gemm_reg_n128h_kernel<WARPS, USE_MT3>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

#define HCU_REG_N128H_WRAP(NAME, WARPS, USE_MT3)                              \
    extern "C" int hcu_fp8_gemm_l1_##NAME(                                    \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n, float clamp,     \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_n128h_launch<WARPS, USE_MT3>(                 \
            x, xs, w, ws, off, out, e, k, n, clamp, stream);                  \
    }

HCU_REG_N128H_WRAP(n128h, 4, true)
HCU_REG_N128H_WRAP(n128h2, 4, false)