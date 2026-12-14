// Register-direct FP8 GEMM tile body and the plain per-(expert, N32) kernel.
//
// The family is `gemm_n<TILE>`: the number is the output columns one CTA
// covers (32 / 64 / 128).  Weights are read in the fragment-interleaved
// register layout, so they never pass through LDS.
//
// Weights use the fragment-interleaved layout produced by
// ``tile_fp8_weights_reg``: for every (expert, N32 tile, K32 tile) the 1024
// bytes are stored as 64 lanes x 16 bytes, and each lane's 16 bytes contain
// the two N16 B fragments consumed by the two du_mma calls.  A single 16-byte
// global load per lane therefore feeds both MMAs directly from VGPRs; weight
// bytes never go through LDS.
template <bool FUSE_L1>
__device__ __forceinline__ void hcu_gemm_reg_tile_body(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int e, int nt, int K,
        int N, float clamp, float* tile) {
    constexpr int STAGES = 2;
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;
    const int nt32 = N >> 5;
    const int ktiles = K >> 5;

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
                ((((int64_t)e * nt32 + nt) * ktiles + kt) * 64 + lane) * 16;
            bv = *reinterpret_cast<const uint4*>(w + base);
        };

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < ktiles) load_chunk(s, b[s], a[s]);
        }
        for (int kt = 0; kt < ktiles; ++kt) {
            const int next = kt + STAGES - 1;
            if (next < ktiles) load_chunk(next, b[STAGES - 1], a[STAGES - 1]);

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

        du_store_matrix_sync(tile, acc[0], 32, mem_row_major);
        du_store_matrix_sync(tile + 16, acc[1], 32, mem_row_major);
        hcu_workgroup_barrier();
        if constexpr (FUSE_L1) {
            const int mid_cols = N >> 1;
            for (int idx = lane; idx < 256; idx += blockDim.x) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int row = row0 + r;
                const int col = nt * 16 + c;
                if (row < end) {
                    const int tile_idx = c >> 3;
                    const int cc = c & 7;
                    const int base_col = tile_idx * 16;
                    const float xs = x_scale[row];
                    const int64_t sbase = (int64_t)e * N + nt * 32 +
                                          base_col;
                    float gate = tile[r * 32 + base_col + cc] * xs *
                                 w_scale[sbase + cc];
                    float up = tile[r * 32 + base_col + 8 + cc] * xs *
                               w_scale[sbase + 8 + cc];
                    gate = fminf(gate, clamp);
                    up = fmaxf(-clamp, fminf(clamp, up));
                    const float value = (gate / (1.0f + expf(-gate))) * up;
                    out[(int64_t)row * mid_cols + col] =
                        __float2bfloat16(value);
                }
            }
        } else {
            for (int idx = lane; idx < 512; idx += blockDim.x) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int row = row0 + r;
                const int col = nt * 32 + c;
                if (row < end) {
                    const float value = tile[idx] * x_scale[row] *
                                        w_scale[(int64_t)e * N + col];
                    out[(int64_t)row * N + col] = __float2bfloat16(value);
                }
            }
        }
        hcu_workgroup_barrier();
    }
}

template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_reg_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp) {
    __shared__ float tile[16 * 32];
    hcu_gemm_reg_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets, out,
                                    blockIdx.y, blockIdx.x, K, N, clamp, tile);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_reg_launch(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const dim3 grid(n / 32, experts);
    hcu_fp8_gemm_reg_kernel<FUSE_L1><<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_gemm_l1_reg(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    return hcu_fp8_gemm_reg_launch<true>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_reg(const void* x, const void* x_scale,
                                    const void* w, const void* w_scale,
                                    const void* offsets, void* out,
                                    int experts, int k, int n,
                                    hipStream_t stream) {
    return hcu_fp8_gemm_reg_launch<false>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, 0.0f, stream);
}