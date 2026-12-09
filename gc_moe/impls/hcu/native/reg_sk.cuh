// Split-K register-direct FP8 GEMM.
//
// WARPS warps in one CTA compute the same (expert, N32, M16) tile over
// disjoint K slices.  Each warp writes its FP32 accumulator tile to shared
// memory; after a CTA barrier the warps cooperatively reduce the slices and
// apply the scale/SwiGLU epilogue.  Weight bytes still go from VMEM to VGPRs;
// LDS is only used for the partial accumulator tiles and the reduction.
template <bool FUSE_L1, int WARPS, int STAGES>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_reg_sk_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp) {
    const int e = blockIdx.y;
    const int tn = blockIdx.x;  // N32 tile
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
    const int k_per = (ktiles + WARPS - 1) / WARPS;
    const int k0 = warp * k_per;
    const int k1 = (k0 + k_per < ktiles) ? (k0 + k_per) : ktiles;
    __shared__ float partial[WARPS][16 * 32];

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        uint4 b[STAGES];
        uint2 a[STAGES];

        auto load_chunk = [&](int kt, uint4& bv, uint2& av) {
            int row = row0 + frag_row;
            if (row >= end) row = end - 1;
            av = *reinterpret_cast<const uint2*>(
                x + (int64_t)row * K + kt * 32 + frag_col);
            const int64_t base =
                ((((int64_t)e * nt32 + tn) * ktiles + kt) * 64 + lane) * 16;
            bv = *reinterpret_cast<const uint4*>(w + base);
        };

        const int count = k1 - k0;
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < count) load_chunk(k0 + s, b[s], a[s]);
        }
        for (int i = 0; i < count; ++i) {
            const int kt = k0 + i;
            const int next = i + STAGES - 1;
            if (next < count) load_chunk(k0 + next, b[STAGES - 1], a[STAGES - 1]);

            const uint4 bv = b[0];
            const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                 make_uint2(bv.z, bv.w)};
            DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> af;
            *reinterpret_cast<uint2*>(af.x) = a[0];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> bfr;
                *reinterpret_cast<uint2*>(bfr.x) = bf[n];
                const auto old = acc[n];
                du_mma_sync(acc[n], af, bfr, old);
            }
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {
                b[s] = b[s + 1];
                a[s] = a[s + 1];
            }
        }

        du_store_matrix_sync(partial[warp], acc[0], 32, mem_row_major);
        du_store_matrix_sync(partial[warp] + 16, acc[1], 32, mem_row_major);
        hcu_workgroup_barrier();

        if constexpr (FUSE_L1) {
            const int mid_cols = N >> 1;
            for (int idx = warp * 64 + lane; idx < 256;
                 idx += 64 * WARPS) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int row = row0 + r;
                const int col = tn * 16 + c;
                if (row < end) {
                    float gate = 0.0f;
                    float up = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) {
                        gate += partial[w][r * 32 + c];
                        up += partial[w][r * 32 + 16 + c];
                    }
                    const float xs = x_scale[row];
                    const int64_t sbase = (int64_t)e * N + tn * 32;
                    gate *= xs * w_scale[sbase + c];
                    up *= xs * w_scale[sbase + 16 + c];
                    gate = fminf(gate, clamp);
                    up = fmaxf(-clamp, fminf(clamp, up));
                    const float value = (gate / (1.0f + expf(-gate))) * up;
                    out[(int64_t)row * mid_cols + col] =
                        __float2bfloat16(value);
                }
            }
        } else {
            for (int idx = warp * 64 + lane; idx < 512;
                 idx += 64 * WARPS) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int row = row0 + r;
                const int col = tn * 32 + c;
                if (row < end) {
                    float value = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) value += partial[w][idx];
                    value *= x_scale[row] * w_scale[(int64_t)e * N + col];
                    out[(int64_t)row * N + col] = __float2bfloat16(value);
                }
            }
        }
        hcu_workgroup_barrier();
    }
}

template <bool FUSE_L1, int WARPS, int STAGES>
static int hcu_fp8_gemm_reg_sk_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const dim3 grid(n / 32, experts);
    hcu_fp8_gemm_reg_sk_kernel<FUSE_L1, WARPS, STAGES>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

#define HCU_REG_SK_WRAP(NAME, WARPS, STAGES)                                  \
    extern "C" int hcu_fp8_gemm_l1_##NAME(                                    \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n, float clamp,     \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_sk_launch<true, WARPS, STAGES>(               \
            x, xs, w, ws, off, out, e, k, n, clamp, stream);                  \
    }                                                                         \
    extern "C" int hcu_fp8_gemm_lds_##NAME(                                   \
            const void* x, const void* xs, const void* w, const void* ws,     \
            const void* off, void* out, int e, int k, int n,                  \
            hipStream_t stream) {                                             \
        return hcu_fp8_gemm_reg_sk_launch<false, WARPS, STAGES>(              \
            x, xs, w, ws, off, out, e, k, n, 0.0f, stream);                   \
    }

HCU_REG_SK_WRAP(sk4s2, 4, 2)
HCU_REG_SK_WRAP(sk8s2, 8, 2)