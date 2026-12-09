#include <cstdlib>
#include <cstdio>
template <bool FUSE_L1>
__device__ __forceinline__ void hcu_gemm_tile_body(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int e, int nt, int K,
        int N, float clamp, uint8_t (*lds_b)[2][1024], float* tile) {
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int kblocks = K >> 6;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        auto b_base = [&](int n, int kb) {
            return (((int64_t)e * ntiles + nt * 2 + n) * ktiles + kb * 2) * 512;
        };
        uint4 g0 = *reinterpret_cast<const uint4*>(
            w + b_base(0, 0) + lane * 16);
        uint4 g1 = *reinterpret_cast<const uint4*>(
            w + b_base(1, 0) + lane * 16);
        *reinterpret_cast<uint4*>(lds_b[0][0] + lane * 16) = g0;
        *reinterpret_cast<uint4*>(lds_b[0][1] + lane * 16) = g1;
        hcu_workgroup_barrier();

        for (int kb = 0; kb < kblocks; ++kb) {
            const int buf = kb & 1;
            const bool more = kb + 1 < kblocks;
            uint4 n0;
            uint4 n1;
            if (more) {
                n0 = *reinterpret_cast<const uint4*>(
                    w + b_base(0, kb + 1) + lane * 16);
                n1 = *reinterpret_cast<const uint4*>(
                    w + b_base(1, kb + 1) + lane * 16);
            }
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
                        lds_b[buf][n] + c * 512 + frag_row * 32 + frag_col);
                    DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> b;
                    *reinterpret_cast<uint2*>(b.x) = b_frag;
                    const auto old = acc[n];
                    du_mma_sync(acc[n], a, b, old);
                }
            }
            if (more) {
                *reinterpret_cast<uint4*>(lds_b[buf ^ 1][0] + lane * 16) = n0;
                *reinterpret_cast<uint4*>(lds_b[buf ^ 1][1] + lane * 16) = n1;
                hcu_workgroup_barrier();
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
                    const float xs = x_scale[row];
                    const int64_t sbase = (int64_t)e * N + nt * 32;
                    float gate = tile[r * 32 + c] * xs * w_scale[sbase + c];
                    float up = tile[r * 32 + 16 + c] * xs *
                               w_scale[sbase + 16 + c];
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
__global__ void hcu_fp8_gemm_part_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int* counters, int parts) {
    const int nt = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ uint8_t lds_b[2][2][1024];
    __shared__ float tile[16 * 32];
    __shared__ int s_part;

    if (lane == 0) s_part = atomicAdd(&counters[nt], 1);
    hcu_workgroup_barrier();
    const int part = s_part;
    if (part >= parts) return;
    const int per = (experts + parts - 1) / parts;
    int begin = part * per;
    int end = begin + per;
    if (end > experts) end = experts;
    for (int e = begin; e < end; ++e) {
        if (offsets[e] < offsets[e + 1]) {
            hcu_gemm_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets, out,
                                        e, nt, K, N, clamp, lds_b, tile);
        }
    }
}

template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_static_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int parts) {
    const int nt = blockIdx.x;
    const int part = blockIdx.y;
    const int per = (experts + parts - 1) / parts;
    int begin = part * per;
    int end = begin + per;
    if (end > experts) end = experts;
    __shared__ uint8_t lds_b[2][2][1024];
    __shared__ float tile[16 * 32];
    for (int e = begin; e < end; ++e) {
        if (offsets[e] < offsets[e + 1]) {
            hcu_gemm_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets, out,
                                        e, nt, K, N, clamp, lds_b, tile);
        }
    }
}

template <bool FUSE_L1>
__device__ __forceinline__ void hcu_direct_tile_body(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int e, int nt, int K,
        int N, float clamp, float* tile) {
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        uint2 a[2];
        uint2 b[2][2];

        auto load_chunk = [&](int k, uint2* a_frag, uint2* b_frag) {
            int row = row0 + frag_row;
            if (row >= end) row = end - 1;
            *a_frag = *reinterpret_cast<const uint2*>(
                x + (int64_t)row * K + k + frag_col);
            const int kt = k >> 5;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int64_t base =
                    (((int64_t)e * ntiles + nt * 2 + n) * ktiles + kt) * 512;
                b_frag[n] = hcu_load_stream(
                    reinterpret_cast<const unsigned long long*>(
                        w + base + frag_row * 32 + frag_col));
            }
        };

        load_chunk(0, &a[0], b[0]);
        for (int k = 0; k < K; k += 32) {
            const int next = k + 32;
            if (next < K) load_chunk(next, &a[1], b[1]);
            DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> af;
            *reinterpret_cast<uint2*>(af.x) = a[0];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> bf;
                *reinterpret_cast<uint2*>(bf.x) = b[0][n];
                const auto old = acc[n];
                du_mma_sync(acc[n], af, bf, old);
            }
            a[0] = a[1];
            b[0][0] = b[1][0];
            b[0][1] = b[1][1];
        }

#pragma unroll
        for (int n = 0; n < 2; ++n)
            du_store_matrix_sync(tile + n * 16, acc[n], 32, mem_row_major);
        hcu_workgroup_barrier();
        if constexpr (FUSE_L1) {
            const int mid_cols = N >> 1;
            for (int idx = lane; idx < 256; idx += blockDim.x) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int row = row0 + r;
                const int col = nt * 16 + c;
                if (row < end) {
                    const float xs = x_scale[row];
                    const int64_t sbase = (int64_t)e * N + nt * 32;
                    float gate = tile[r * 32 + c] * xs * w_scale[sbase + c];
                    float up = tile[r * 32 + 16 + c] * xs *
                               w_scale[sbase + 16 + c];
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
__global__ void hcu_fp8_gemm_fastd_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int* counters) {
    const int nt = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ float tile[16 * 32];
    __shared__ int s_table[256];
    __shared__ int s_active;

    if (lane == 0) {
        int n = 0;
        for (int e = 0; e < experts; ++e) {
            if (offsets[e] < offsets[e + 1]) s_table[n++] = e;
        }
        s_active = n;
    }
    hcu_workgroup_barrier();
    const int active = s_active;

    for (;;) {
        int work = 0;
        if (lane == 0) work = atomicAdd(&counters[nt], 1);
        work = __shfl(work, 0, 64);
        if (work >= active) break;
        const int e = s_table[work];
        hcu_direct_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets, out, e,
                                      nt, K, N, clamp, tile);
    }
}

static int hcu_occupancy_parts(const void* kernel, int ntiles) {
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, kernel, HCU_MMA_THREADS, 0) != hipSuccess || blocks < 1) {
        blocks = 8;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess ||
        prop.multiProcessorCount < 1) {
        return 8;
    }
    const int total = blocks * prop.multiProcessorCount;
    int parts = total / ntiles;
    if (parts < 1) parts = 1;
    if (getenv("HCU_PERSIST_DEBUG")) {
        std::printf("[persist] blocks/CU=%d CUs=%d total=%d ntiles=%d parts=%d\n",
                    blocks, prop.multiProcessorCount, total, ntiles, parts);
    }
    return parts;
}

static int* g_fast_counters = nullptr;
static int g_fast_counter_cap = 0;
static int g_part_p = -1;
static int g_static_p = -1;
static int g_fastd_p_l1 = -1;
static int g_fastd_p_l2 = -1;

static void hcu_fast_counters_ensure(int ntiles) {
    if (ntiles > g_fast_counter_cap) {
        if (g_fast_counters) hipFree(g_fast_counters);
        hipMalloc(&g_fast_counters, sizeof(int) * ntiles);
        g_fast_counter_cap = ntiles;
    }
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_part_launch(const void* x, const void* x_scale,
                                    const void* w, const void* w_scale,
                                    const void* offsets, void* out,
                                    int experts, int k, int n, float clamp,
                                    hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 63) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    hcu_fast_counters_ensure(ntiles);
    hipMemsetAsync(g_fast_counters, 0, sizeof(int) * ntiles, stream);
    if (g_part_p < 0) {
        const char* s = getenv("HCU_PART_P");
        g_part_p = s ? atoi(s)
                     : hcu_occupancy_parts(
                           (const void*)hcu_fp8_gemm_part_kernel<FUSE_L1>,
                           ntiles);
        if (g_part_p < 1) g_part_p = 1;
    }
    const dim3 grid(ntiles, g_part_p);
    hcu_fp8_gemm_part_kernel<FUSE_L1><<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n, clamp,
        g_fast_counters, g_part_p);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_l1_part(const void* x, const void* x_scale,
                                    const void* w, const void* w_scale,
                                    const void* offsets, void* out,
                                    int experts, int k, int n, float clamp,
                                    hipStream_t stream) {
    return hcu_fp8_gemm_part_launch<true>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_static_launch(const void* x, const void* x_scale,
                                      const void* w, const void* w_scale,
                                      const void* offsets, void* out,
                                      int experts, int k, int n, float clamp,
                                      hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 63) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    if (g_static_p < 0) {
        const char* s = getenv("HCU_STATIC_P");
        g_static_p = s ? atoi(s)
                       : hcu_occupancy_parts(
                             (const void*)hcu_fp8_gemm_static_kernel<FUSE_L1>,
                             ntiles);
        if (g_static_p < 1) g_static_p = 1;
    }
    const dim3 grid(ntiles, g_static_p);
    hcu_fp8_gemm_static_kernel<FUSE_L1>
        <<<grid, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n,
            clamp, g_static_p);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_lds_static(const void* x, const void* x_scale,
                                       const void* w, const void* w_scale,
                                       const void* offsets, void* out,
                                       int experts, int k, int n,
                                       hipStream_t stream) {
    return hcu_fp8_gemm_static_launch<false>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, 0.0f, stream);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_fastd_launch(const void* x, const void* x_scale,
                                     const void* w, const void* w_scale,
                                     const void* offsets, void* out,
                                     int experts, int k, int n, float clamp,
                                     hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    hcu_fast_counters_ensure(ntiles);
    hipMemsetAsync(g_fast_counters, 0, sizeof(int) * ntiles, stream);
    int& fastd_p = FUSE_L1 ? g_fastd_p_l1 : g_fastd_p_l2;
    if (fastd_p < 0) {
        const char* s = getenv("HCU_FASTD_P");
        fastd_p = s ? atoi(s)
                    : hcu_occupancy_parts(
                          (const void*)hcu_fp8_gemm_fastd_kernel<FUSE_L1>,
                          ntiles);
        if (fastd_p < 1) fastd_p = 1;
    }
    const dim3 grid(ntiles, fastd_p);
    hcu_fp8_gemm_fastd_kernel<FUSE_L1>
        <<<grid, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n,
            clamp, g_fast_counters);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_l1_fastd(const void* x, const void* x_scale,
                                     const void* w, const void* w_scale,
                                     const void* offsets, void* out,
                                     int experts, int k, int n, float clamp,
                                     hipStream_t stream) {
    return hcu_fp8_gemm_fastd_launch<true>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

extern "C" int hcu_fp8_gemm_lds_fastd(const void* x, const void* x_scale,
                                      const void* w, const void* w_scale,
                                      const void* offsets, void* out,
                                      int experts, int k, int n,
                                      hipStream_t stream) {
    return hcu_fp8_gemm_fastd_launch<false>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, 0.0f, stream);
}