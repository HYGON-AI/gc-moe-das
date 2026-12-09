// N96 register-direct FP8 GEMM on the pair-adjacent N32 packing.
//
// A CTA covers three consecutive N32 blocks (6 N16 tiles) and reads them as
// three fully coalesced 1 KB 16-byte-vector streams; KPAR walks each block's
// K range contiguously.  The K-split warps reduce their KPAR partials in
// registers and publish the six tiles to LDS in two phases of three tiles.
// The 12 KB partial buffer keeps 5 CTAs resident per CU (20 warps) instead
// of the 2 CTAs a single 24 KB phase would allow.
//
// N96 halves the remaining A traffic versus N64 and is selected for L1 when
// experts average at least 12 routed rows.  L2 stays on N64 because the
// hidden size is not a multiple of 96.
template <bool FUSE_L1, int WARPS, int KPAR, int PHASES, bool PACK96>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_reg_n96_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp) {
    constexpr int TPP = 6 / PHASES;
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
    const int nt96 = N / 96;
    const int ktiles = K >> 5;
    const int k_per = ktiles / WARPS;
    const int k0 = warp * k_per;
    const int64_t block_stride = (int64_t)ktiles * 1024;
    __shared__ float partial[WARPS][16 * PART_COLS];

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[KPAR][6]{};

        for (int i = 0; i < k_per; i += KPAR) {
            uint4 b[KPAR][3];
            uint2 a[KPAR];
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                int row = row0 + frag_row;
                if (row >= end) row = end - 1;
                const int kt = k0 + i + j;
                a[j] = *reinterpret_cast<const uint2*>(
                    x + (int64_t)row * K + kt * 32 + frag_col);
                int64_t base;
                if constexpr (PACK96) {
                    base = ((((int64_t)e * nt96 + g) * ktiles + kt) * 3 *
                            64 + lane) * 16;
                } else {
                    base = ((((int64_t)e * nt32 + g * 3) * ktiles + kt) *
                            64 + lane) * 16;
                }
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if constexpr (PACK96) {
                        b[j][s] = *reinterpret_cast<const uint4*>(
                            w + base + s * 1024);
                    } else {
                        b[j][s] = *reinterpret_cast<const uint4*>(
                            w + base + s * block_stride);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                           row_major> af;
                *reinterpret_cast<uint2*>(af.x) = a[j];
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const uint4 bv = b[j][s];
                    const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                         make_uint2(bv.z, bv.w)};
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3,
                                   col_major> bfr;
                        *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                        const int tile = s * 2 + t;
                        const auto old = acc[j][tile];
                        du_mma_sync(acc[j][tile], af, bfr, old);
                    }
                }
            }
        }

#pragma unroll
        for (int j = 1; j < KPAR; ++j) {
#pragma unroll
            for (int t = 0; t < 6; ++t) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[0][t].x[q] += acc[j][t].x[q];
            }
        }

        for (int ph = 0; ph < PHASES; ++ph) {
#pragma unroll
            for (int u = 0; u < TPP; ++u) {
                const int t = ph * TPP + u;
                du_store_matrix_sync(partial[warp] + u * 16, acc[0][t],
                                     PART_COLS, mem_row_major);
            }
            hcu_workgroup_barrier();

            if constexpr (FUSE_L1) {
                const int mid_cols = N >> 1;
                constexpr int kCols = TPP * 8;
                for (int idx = warp * 64 + lane; idx < 16 * kCols;
                     idx += 64 * WARPS) {
                    const int r = idx / kCols;
                    const int o = idx - r * kCols;
                    const int u = o >> 3;
                    const int cc = o & 7;
                    const int t = ph * TPP + u;
                    const int row = row0 + r;
                    if (row < end) {
                        float gate = 0.0f;
                        float up = 0.0f;
#pragma unroll
                        for (int w = 0; w < WARPS; ++w) {
                            gate += partial[w][r * PART_COLS + u * 16 + cc];
                            up += partial[w][r * PART_COLS + u * 16 + 8 + cc];
                        }
                        const float xs = x_scale[row];
                        const int64_t sbase =
                            (int64_t)e * N + g * 96 + t * 16;
                        gate *= xs * w_scale[sbase + cc];
                        up *= xs * w_scale[sbase + 8 + cc];
                        gate = fminf(gate, clamp);
                        up = fmaxf(-clamp, fminf(clamp, up));
                        const float value =
                            (gate / (1.0f + expf(-gate))) * up;
                        out[(int64_t)row * mid_cols + g * 48 + t * 8 + cc] =
                            __float2bfloat16(value);
                    }
                }
            } else {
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
                        for (int w = 0; w < WARPS; ++w)
                            value += partial[w][r * PART_COLS + u * 16 + cc];
                        const int col = g * 96 + (ph * TPP + u) * 16 + cc;
                        value *= x_scale[row] *
                                 w_scale[(int64_t)e * N + col];
                        out[(int64_t)row * N + col] = __float2bfloat16(value);
                    }
                }
            }
            hcu_workgroup_barrier();
        }
    }
}

template <bool FUSE_L1, int WARPS, int KPAR, int PHASES, bool PACK96>
static int hcu_fp8_gemm_reg_n96_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n % 96)) return 2;
    if (((k >> 5) % (WARPS * KPAR)) != 0) return 2;
    const dim3 grid(n / 96, experts);
    hcu_fp8_gemm_reg_n96_kernel<FUSE_L1, WARPS, KPAR, PHASES, PACK96>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

#define HCU_REG_N96_WRAP(NAME, WARPS, KPAR, PHASES, PACK96)                  \
    extern "C" int hcu_fp8_gemm_l1_##NAME(                                    \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n, float clamp,     \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_n96_launch<true, WARPS, KPAR, PHASES,        \
                                            PACK96>(                          \
            x, xs, w, ws, off, out, e, k, n, clamp, stream);                  \
    }                                                                         \
    extern "C" int hcu_fp8_gemm_lds_##NAME(                                   \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n,                  \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_n96_launch<false, WARPS, KPAR, PHASES,       \
                                            PACK96>(                          \
            x, xs, w, ws, off, out, e, k, n, 0.0f, stream);                   \
    }
HCU_REG_N96_WRAP(n96, 4, 2, 2, false)
