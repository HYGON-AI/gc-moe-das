
__device__ __forceinline__ void hcu_wave_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

template <int NT>
__global__ void hcu_fp8_gemm_l1_nt_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int K, int N,
        float clamp) {
    constexpr int WAVES = NT / 2;
    const int e = blockIdx.y;
    const int nt = blockIdx.x;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int kblocks = K >> 6;
    const int mid_cols = N >> 1;
    __shared__ uint8_t lds_b[2][NT][1024];
    __shared__ float tile[WAVES][16 * 32];

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        const int t0 = nt * NT + wave * 2;

        auto b_base = [&](int n, int kb) {
            return (((int64_t)e * ntiles + t0 + n) * ktiles + kb * 2) * 512;
        };
        auto load_b = [&](int kb, uint4& r0, uint4& r1) {
            r0 = *reinterpret_cast<const uint4*>(
                w + b_base(0, kb) + lane * 16);
            r1 = *reinterpret_cast<const uint4*>(
                w + b_base(1, kb) + lane * 16);
        };
        auto store_b = [&](int buf, const uint4& r0, const uint4& r1) {
            *reinterpret_cast<uint4*>(lds_b[buf][wave * 2] + lane * 16) = r0;
            *reinterpret_cast<uint4*>(lds_b[buf][wave * 2 + 1] + lane * 16) =
                r1;
        };

        uint4 g0;
        uint4 g1;
        load_b(0, g0, g1);
        store_b(0, g0, g1);
        hcu_wave_barrier();

        for (int kb = 0; kb < kblocks; ++kb) {
            const int buf = kb & 1;
            const bool more = kb + 1 < kblocks;
            uint4 n0;
            uint4 n1;
            if (more) load_b(kb + 1, n0, n1);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint2 a_frag = *reinterpret_cast<const uint2*>(
                    x + (int64_t)(row0 + frag_row) * K + kb * 64 + c * 32 +
                    frag_col);
                DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> a;
                *reinterpret_cast<uint2*>(a.x) = a_frag;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint2 b_frag = *reinterpret_cast<const uint2*>(
                        lds_b[buf][wave * 2 + n] + c * 512 +
                        frag_row * 32 + frag_col);
                    DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> b;
                    *reinterpret_cast<uint2*>(b.x) = b_frag;
                    const auto old = acc[n];
                    du_mma_sync(acc[n], a, b, old);
                }
            }
            if (more) {
                store_b(buf ^ 1, n0, n1);
                hcu_wave_barrier();
            }
        }

        du_store_matrix_sync(tile[wave], acc[0], 32, mem_row_major);
        du_store_matrix_sync(tile[wave] + 16, acc[1], 32, mem_row_major);
        hcu_wave_barrier();
        for (int idx = lane; idx < 256; idx += 64) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int row = row0 + r;
            const int col = t0 * 8 + c;
            if (row < end) {
                const float xs = x_scale[row];
                const int64_t sbase = (int64_t)e * N + t0 * 16;
                float gate = tile[wave][r * 32 + c] * xs * w_scale[sbase + c];
                float up = tile[wave][r * 32 + 16 + c] * xs *
                           w_scale[sbase + 16 + c];
                gate = fminf(gate, clamp);
                up = fmaxf(-clamp, fminf(clamp, up));
                const float value = (gate / (1.0f + expf(-gate))) * up;
                out[(int64_t)row * mid_cols + col] =
                    __float2bfloat16(value);
            }
        }
        hcu_wave_barrier();
    }
}

template <int NT>
static int hcu_fp8_gemm_l1_nt_launch(const void* x, const void* x_scale,
                                     const void* w, const void* w_scale,
                                     const void* offsets, void* out,
                                     int experts, int k, int n, float clamp,
                                     hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (n % (16 * NT))) return 0;
    const dim3 grid(n / (16 * NT), experts);
    const int threads = 64 * (NT / 2);
    hcu_fp8_gemm_l1_nt_kernel<NT><<<grid, threads, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_l1_n64(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    return hcu_fp8_gemm_l1_nt_launch<4>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

extern "C" int hcu_fp8_gemm_l1_n128(const void* x, const void* x_scale,
                                    const void* w, const void* w_scale,
                                    const void* offsets, void* out,
                                    int experts, int k, int n, float clamp,
                                    hipStream_t stream) {
    return hcu_fp8_gemm_l1_nt_launch<8>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}