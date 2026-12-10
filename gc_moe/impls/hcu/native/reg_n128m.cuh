// N128 L2 with two M tiles per CTA (MT2).
//
// Each K32 slice loads B once and feeds both M16 accumulators, so a CTA
// with two M tiles issues 16 independent MMAs per KPAR slice and halves the
// weight re-read for experts that need more than one M tile.  Four warps
// split K; the eight tiles are published to LDS in PHASES groups.
template <int WARPS, int KPAR, int PHASES>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_reg_n128m_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N) {
    constexpr int TPP = 8 / PHASES;
    constexpr int PART_COLS = TPP * 16;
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
    const int nt32 = N >> 5;
    const int ktiles = K >> 5;
    const int k_per = ktiles / WARPS;
    const int k0 = warp * k_per;
    const int64_t block_stride = (int64_t)ktiles * 1024;
    __shared__ float partial[WARPS][16 * PART_COLS];

    for (int m0 = 0; m0 < mtiles; m0 += 2) {
        const int nm = (mtiles - m0 < 2) ? (mtiles - m0) : 2;
        const int row00 = start + (m0 << 4);
        const int row01 = row00 + 16;
        DUFragment<accumulator, 16, 16, 32, float> acc[KPAR][2][8]{};

        for (int i = 0; i < k_per; i += KPAR) {
            uint4 b[KPAR][4];
            uint2 a[KPAR][2];
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                const int kt = k0 + i + j;
                const int64_t base =
                    ((((int64_t)e * nt32 + g * 4) * ktiles + kt) * 64 +
                     lane) * 16;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    b[j][s] = *reinterpret_cast<const uint4*>(
                        w + base + s * block_stride);
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    if (m < nm) {
                        int row = row00 + m * 16 + frag_row;
                        if (row >= end) row = end - 1;
                        a[j][m] = *reinterpret_cast<const uint2*>(
                            x + (int64_t)row * K + kt * 32 + frag_col);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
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
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        acc[0][m][t].x[q] += acc[j][m][t].x[q];
                }
            }
        }

        for (int m = 0; m < 2; ++m) {
            if (m < nm) {
                const int row0 = row00 + m * 16;
                for (int ph = 0; ph < PHASES; ++ph) {
#pragma unroll
                    for (int u = 0; u < TPP; ++u) {
                        const int t = ph * TPP + u;
                        du_store_matrix_sync(partial[warp] + u * 16,
                                             acc[0][m][t], PART_COLS,
                                             mem_row_major);
                    }
                    hcu_workgroup_barrier();

                    constexpr int kCols = TPP * 16;
                    for (int idx = warp * 64 + lane; idx < 16 * kCols;
                         idx += 64 * WARPS) {
                        const int r = idx / kCols;
                        const int c = idx - r * kCols;
                        const int u = c >> 4;
                        const int cc = c & 15;
                        const int row = row0 + r;
                        if (row < end) {
                            float value = 0.0f;
#pragma unroll
                            for (int w2 = 0; w2 < WARPS; ++w2)
                                value += partial[w2][r * PART_COLS +
                                                     u * 16 + cc];
                            const int col =
                                g * 128 + (ph * TPP + u) * 16 + cc;
                            value *= x_scale[row] *
                                     w_scale[(int64_t)e * N + col];
                            out[(int64_t)row * N + col] =
                                __float2bfloat16(value);
                        }
                    }
                    hcu_workgroup_barrier();
                }
            }
        }
    }
}

template <int WARPS, int KPAR, int PHASES>
static int hcu_fp8_gemm_reg_n128m_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n,
        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 127)) return 2;
    if (((k >> 5) % (WARPS * KPAR)) != 0) return 2;
    const dim3 grid(n / 128, experts);
    hcu_fp8_gemm_reg_n128m_kernel<WARPS, KPAR, PHASES>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n);
    return (int)hipGetLastError();
}

#define HCU_REG_N128M_WRAP(NAME, WARPS, KPAR, PHASES)                         \
    extern "C" int hcu_fp8_gemm_lds_##NAME(                                   \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n,                  \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_n128m_launch<WARPS, KPAR, PHASES>(            \
            x, xs, w, ws, off, out, e, k, n, stream);                         \
    }

HCU_REG_N128M_WRAP(n128m, 4, 2, 2)