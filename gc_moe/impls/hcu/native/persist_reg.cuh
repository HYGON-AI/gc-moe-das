// Persistent register-direct FP8 GEMM variants.
//
// The grid is sized to the occupancy limit: CU_count *
// hipOccupancyMaxActiveBlocksPerMultiprocessor CTAs (capped by the number of
// (expert, N32) work items).  B uses the fragment-interleaved layout and goes
// from VMEM straight to VGPRs; LDS only holds the 16x32 FP32 output tile.
static int hcu_reg_cta_total(const void* kernel, int work_items) {
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, kernel, HCU_MMA_THREADS, 0) != hipSuccess || blocks < 1) {
        blocks = 8;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess ||
        prop.multiProcessorCount < 1) {
        return work_items < 8 * 64 ? work_items : 8 * 64;
    }
    int total = blocks * prop.multiProcessorCount;
    if (getenv("HCU_PERSIST_DEBUG")) {
        std::printf("[persist-reg] blocks/CU=%d CUs=%d total=%d work=%d\n",
                    blocks, prop.multiProcessorCount, total, work_items);
    }
    if (total > work_items) total = work_items;
    if (total < 1) total = 1;
    return total;
}

template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_reg_part_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int* counters, int total) {
    const int ntiles = N >> 5;
    const int nt = blockIdx.x % ntiles;
    const int lane = threadIdx.x;
    __shared__ float tile[16 * 32];
    __shared__ int s_part;

    if (lane == 0) s_part = atomicAdd(&counters[nt], 1);
    hcu_workgroup_barrier();
    const int part = s_part;
    const int parts = (total - nt + ntiles - 1) / ntiles;
    if (part >= parts) return;
    const int base = experts / parts;
    const int rem = experts % parts;
    const int begin = part * base + (part < rem ? part : rem);
    const int end = begin + base + (part < rem ? 1 : 0);
    for (int e = begin; e < end; ++e) {
        if (offsets[e] < offsets[e + 1]) {
            hcu_gemm_reg_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets,
                                            out, e, nt, K, N, clamp, tile);
        }
    }
}

template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_reg_static_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int total) {
    const int ntiles = N >> 5;
    const int nt = blockIdx.x % ntiles;
    const int part = blockIdx.x / ntiles;
    const int parts = (total - nt + ntiles - 1) / ntiles;
    if (part >= parts) return;
    const int base = experts / parts;
    const int rem = experts % parts;
    const int begin = part * base + (part < rem ? part : rem);
    const int end = begin + base + (part < rem ? 1 : 0);
    __shared__ float tile[16 * 32];
    for (int e = begin; e < end; ++e) {
        if (offsets[e] < offsets[e + 1]) {
            hcu_gemm_reg_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets,
                                            out, e, nt, K, N, clamp, tile);
        }
    }
}

template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_reg_fastd_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out, int experts, int K,
        int N, float clamp, int* counters) {
    const int ntiles = N >> 5;
    const int nt = blockIdx.x % ntiles;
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
        hcu_gemm_reg_tile_body<FUSE_L1>(x, x_scale, w, w_scale, offsets, out,
                                        e, nt, K, N, clamp, tile);
    }
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_reg_part_launch(const void* x, const void* x_scale,
                                        const void* w, const void* w_scale,
                                        const void* offsets, void* out,
                                        int experts, int k, int n, float clamp,
                                        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    hcu_fast_counters_ensure(ntiles);
    hipMemsetAsync(g_fast_counters, 0, sizeof(int) * ntiles, stream);
    int total = hcu_reg_cta_total(
        (const void*)hcu_fp8_gemm_reg_part_kernel<FUSE_L1>,
        ntiles * experts);
    if (total < ntiles) total = ntiles;
    hcu_fp8_gemm_reg_part_kernel<FUSE_L1>
        <<<total, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n,
            clamp, g_fast_counters, total);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_l1_reg_part(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_reg_part_launch<true>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_reg_static_launch(const void* x, const void* x_scale,
                                          const void* w, const void* w_scale,
                                          const void* offsets, void* out,
                                          int experts, int k, int n,
                                          float clamp, hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    int total = hcu_reg_cta_total(
        (const void*)hcu_fp8_gemm_reg_static_kernel<FUSE_L1>,
        ntiles * experts);
    if (total < ntiles) total = ntiles;
    hcu_fp8_gemm_reg_static_kernel<FUSE_L1>
        <<<total, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n,
            clamp, total);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_lds_reg_static(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_reg_static_launch<false>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, 0.0f, stream);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_reg_fastd_launch(const void* x, const void* x_scale,
                                         const void* w, const void* w_scale,
                                         const void* offsets, void* out,
                                         int experts, int k, int n, float clamp,
                                         hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 31)) return 0;
    const int ntiles = n >> 5;
    hcu_fast_counters_ensure(ntiles);
    hipMemsetAsync(g_fast_counters, 0, sizeof(int) * ntiles, stream);
    int total = hcu_reg_cta_total(
        (const void*)hcu_fp8_gemm_reg_fastd_kernel<FUSE_L1>,
        ntiles * experts);
    if (total < ntiles) total = ntiles;
    hcu_fp8_gemm_reg_fastd_kernel<FUSE_L1>
        <<<total, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, experts, k, n,
            clamp, g_fast_counters);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_l1_reg_fastd(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_reg_fastd_launch<true>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, clamp, stream);
}

extern "C" int hcu_fp8_gemm_lds_reg_fastd(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_reg_fastd_launch<false>(
        x, x_scale, w, w_scale, offsets, out, experts, k, n, 0.0f, stream);
}