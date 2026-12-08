// Native HCU (gfx938) MoE decode kernels.
//
// FP8 projections use the DTK du_mma FP8 MMA builtins (16x16x32), and the
// INT8 kernels below remain as a fallback/reference.  The kernels are compiled
// at first use by the Python loader with hipcc and launched through ctypes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <du_mma.h>

#include <cmath>
#include <cstdint>

#define HCU_BM 32
#define HCU_BN 64
#define HCU_BK 32
#define HCU_THREADS 256
#define HCU_MMA_THREADS 64

using namespace du::dumma;

__global__ void hcu_quantize_rows_fp8_kernel(const __hip_bfloat16* x,
                                             uint8_t* out, float* scale,
                                             int rows, int hidden) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __hip_bfloat16* src = x + (int64_t)row * hidden;
    __shared__ float smem[HCU_THREADS];

    float local = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x)
        local = fmaxf(local, fabsf(__bfloat162float(src[i])));
    smem[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    const float s = (float)((double)fmaxf(smem[0], 1e-10f) / 448.0);
    if (tid == 0) scale[row] = s;
    __syncthreads();

    uint8_t* dst = out + (int64_t)row * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
        __hip_fp8_e4m3 code(__bfloat162float(src[i]) / s);
        dst[i] = *reinterpret_cast<uint8_t*>(&code);
    }
}

__global__ void hcu_fp8_gemm_kernel(const __hip_fp8_e4m3* x,
                                    const float* x_scale,
                                    const __hip_fp8_e4m3* w,
                                    const float* w_scale,
                                    const int32_t* offsets,
                                    __hip_bfloat16* out,
                                    int K, int N) {
    const int e = blockIdx.x;
    const int nt = blockIdx.y;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) / 16;
    __shared__ float tile[16 * 16];

    for (int m0 = 0; m0 < mtiles; m0 += 4) {
        const int left = mtiles - m0;
        const int nm = left < 4 ? left : 4;
        DUFragment<accumulator, 16, 16, 32, float> acc[4]{};
        uint2 cur_a[4];
        uint2 next_a[4];
        uint2 cur_b;
        uint2 next_b;

        auto load_chunk = [&](int k, uint2* a_frag, uint2& b_frag) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < nm) {
                    const int row0 = start + (m0 + m) * 16;
                    int row = row0 + frag_row;
                    if (row >= end) row = end - 1;
                    a_frag[m] = *reinterpret_cast<const uint2*>(
                        x + (int64_t)row * K + k + frag_col);
                }
            }
            b_frag = *reinterpret_cast<const uint2*>(
                w + ((int64_t)e * N + nt * 16 + frag_row) * K + k + frag_col);
        };

        load_chunk(0, cur_a, cur_b);
        for (int k = 0; k < K; k += 32) {
            const bool more = k + 32 < K;
            if (more) load_chunk(k + 32, next_a, next_b);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < nm) {
                    DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> a;
                    DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> b;
                    *reinterpret_cast<uint2*>(a.x) = cur_a[m];
                    *reinterpret_cast<uint2*>(b.x) = cur_b;
                    const auto c = acc[m];
                    du_mma_sync(acc[m], a, b, c);
                }
            }
            if (more) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) cur_a[m] = next_a[m];
                }
                cur_b = next_b;
            }
        }

#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nm) {
                du_store_matrix_sync(tile, acc[m], 16, mem_row_major);
                __syncthreads();
                const int row0 = start + (m0 + m) * 16;
                for (int idx = lane; idx < 256; idx += blockDim.x) {
                    const int r = idx / 16;
                    const int c = idx % 16;
                    const int row = row0 + r;
                    const int col = nt * 16 + c;
                    if (row < end) {
                        const float value = tile[idx] * x_scale[row] *
                                            w_scale[(int64_t)e * N + col];
                        out[(int64_t)row * N + col] = __float2bfloat16(value);
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void hcu_swiglu_fp8_kernel(const __hip_bfloat16* gate_up,
                                      uint8_t* act, float* act_scale,
                                      const int32_t* offsets, int experts,
                                      int intermediate, float clamp) {
    __shared__ float smem[HCU_THREADS];
    const int total = offsets[experts];
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int tid = threadIdx.x;
        const __hip_bfloat16* src = gate_up + (int64_t)row * 2 * intermediate;
        float local = 0.0f;
        for (int i = tid; i < intermediate; i += blockDim.x) {
            float gate = __bfloat162float(src[i]);
            float up = __bfloat162float(src[intermediate + i]);
            gate = fminf(gate, clamp);
            up = fmaxf(-clamp, fminf(clamp, up));
            const float value = (gate / (1.0f + expf(-gate))) * up;
            local = fmaxf(local, fabsf(value));
        }
        smem[tid] = local;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
            __syncthreads();
        }
        const float s = (float)((double)fmaxf(smem[0], 1e-10f) / 448.0);
        if (tid == 0) act_scale[row] = s;
        __syncthreads();
        uint8_t* dst = act + (int64_t)row * intermediate;
        for (int i = tid; i < intermediate; i += blockDim.x) {
            float gate = __bfloat162float(src[i]);
            float up = __bfloat162float(src[intermediate + i]);
            gate = fminf(gate, clamp);
            up = fmaxf(-clamp, fminf(clamp, up));
            const float value = (gate / (1.0f + expf(-gate))) * up;
            __hip_fp8_e4m3 code(value / s);
            dst[i] = *reinterpret_cast<uint8_t*>(&code);
        }
        __syncthreads();
    }
}

// INT8 fallback kernels -----------------------------------------------------

__global__ void hcu_quantize_rows_kernel(const __hip_bfloat16* x, int8_t* out,
                                         float* scale, int rows, int hidden) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __hip_bfloat16* src = x + (int64_t)row * hidden;
    __shared__ float smem[HCU_THREADS];

    float local = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x)
        local = fmaxf(local, fabsf(__bfloat162float(src[i])));
    smem[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    const float amax = fmaxf(smem[0], 1e-4f);
    const float s = (float)((double)amax / 127.0);
    if (tid == 0) scale[row] = s;
    __syncthreads();

    int8_t* dst = out + (int64_t)row * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __bfloat162float(src[i]) / s;
        int q = (int)nearbyintf(v);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        dst[i] = (int8_t)q;
    }
}

__global__ void hcu_w4a8_gemm_kernel(const int8_t* x, const float* x_scale,
                                     const uint8_t* w, const float* w_scale,
                                     const int32_t* offsets, __hip_bfloat16* out,
                                     int K, int N, int max_rows) {
    const int e = blockIdx.x;
    const int mt = blockIdx.y;
    const int nt = blockIdx.z;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    const int tid = threadIdx.x;
    const int khalf = K >> 1;
    const int64_t w_base = ((int64_t)e * N) * khalf;
    __shared__ int8_t As[HCU_BM * HCU_BK];
    __shared__ int8_t Bs[HCU_BK * HCU_BN];

    int out_m[8];
    int out_n[8];
    int32_t acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = tid + j * HCU_THREADS;
        out_m[j] = idx / HCU_BN;
        out_n[j] = idx % HCU_BN;
        acc[j] = 0;
    }

    for (int kb = 0; kb < K; kb += HCU_BK) {
        for (int i = tid; i < HCU_BM * HCU_BK; i += HCU_THREADS) {
            const int m = i / HCU_BK;
            const int k = i % HCU_BK;
            const int row = start + mt * HCU_BM + m;
            As[i] = (row < end) ? x[(int64_t)row * K + kb + k] : 0;
        }
        for (int i = tid; i < HCU_BK * HCU_BN; i += HCU_THREADS) {
            const int k = i / HCU_BN;
            const int n = i % HCU_BN;
            const int gk = kb + k;
            const int col = nt * HCU_BN + n;
            int8_t value = 0;
            if (col < N) {
                const uint8_t byte = w[w_base + (int64_t)col * khalf + (gk >> 1)];
                const int q = (gk & 1) ? (int)(byte & 0x0F) : (int)(byte >> 4);
                value = (int8_t)(q >= 8 ? q - 16 : q);
            }
            Bs[i] = value;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = out_m[j];
            const int n = out_n[j];
            int32_t value = acc[j];
#pragma unroll
            for (int k = 0; k < HCU_BK; ++k)
                value += (int32_t)As[m * HCU_BK + k] * (int32_t)Bs[k * HCU_BN + n];
            acc[j] = value;
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = start + mt * HCU_BM + out_m[j];
        const int col = nt * HCU_BN + out_n[j];
        if (row < end && col < N) {
            const float value = (float)acc[j] * x_scale[row] *
                                w_scale[(int64_t)e * N + col];
            out[(int64_t)row * N + col] = __float2bfloat16(value);
        }
    }
}

__global__ void hcu_swiglu_quant_kernel(const __hip_bfloat16* gate_up,
                                        __hip_bfloat16* act, int8_t* act_q,
                                        float* act_scale, int rows,
                                        int intermediate, float clamp) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __hip_bfloat16* src = gate_up + (int64_t)row * 2 * intermediate;
    __hip_bfloat16* dst = act + (int64_t)row * intermediate;
    __shared__ float smem[HCU_THREADS];

    float local = 0.0f;
    for (int i = tid; i < intermediate; i += blockDim.x) {
        float gate = __bfloat162float(src[i]);
        float up = __bfloat162float(src[intermediate + i]);
        gate = fminf(gate, clamp);
        up = fmaxf(-clamp, fminf(clamp, up));
        const float value = (gate / (1.0f + expf(-gate))) * up;
        const __hip_bfloat16 rounded = __float2bfloat16(value);
        dst[i] = rounded;
        local = fmaxf(local, fabsf(__bfloat162float(rounded)));
    }
    smem[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    const float amax = fmaxf(smem[0], 1e-4f);
    const float s = (float)((double)amax / 127.0);
    if (tid == 0) act_scale[row] = s;
    __syncthreads();

    int8_t* qdst = act_q + (int64_t)row * intermediate;
    for (int i = tid; i < intermediate; i += blockDim.x) {
        const float v = __bfloat162float(dst[i]) / s;
        int q = (int)nearbyintf(v);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        qdst[i] = (int8_t)q;
    }
}

__global__ void hcu_combine_kernel(const float* contrib, const float* weights,
                                   __hip_bfloat16* out, int tokens, int topk,
                                   int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tokens * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int h = idx % hidden;
    float value = 0.0f;
    for (int k = 0; k < topk; ++k)
        value += contrib[((int64_t)t * topk + k) * hidden + h] * weights[t * topk + k];
    out[idx] = __float2bfloat16(value);
}

extern "C" int hcu_quantize_rows_fp8(const void* x, void* out, void* scale,
                                     int rows, int hidden, hipStream_t stream) {
    if (rows <= 0) return 0;
    hcu_quantize_rows_fp8_kernel<<<rows, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (uint8_t*)out, (float*)scale, rows, hidden);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm(const void* x, const void* x_scale, const void* w,
                            const void* w_scale, const void* offsets, void* out,
                            int experts, int k, int n, hipStream_t stream) {
    if (experts <= 0 || n <= 0) return 0;
    const dim3 grid(experts, (n + 15) / 16);
    hcu_fp8_gemm_kernel<<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n);
    return (int)hipGetLastError();
}

extern "C" int hcu_swiglu_fp8(const void* gate_up, void* act, void* act_scale,
                              const void* offsets, int experts, int max_routes,
                              int intermediate, float clamp,
                              hipStream_t stream) {
    if (max_routes <= 0) return 0;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_swiglu_fp8_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)gate_up, (uint8_t*)act, (float*)act_scale,
        (const int32_t*)offsets, experts, intermediate, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_quantize_rows(const void* x, void* out, void* scale,
                                 int rows, int hidden, hipStream_t stream) {
    if (rows <= 0) return 0;
    hcu_quantize_rows_kernel<<<rows, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (int8_t*)out, (float*)scale, rows, hidden);
    return (int)hipGetLastError();
}

extern "C" int hcu_w4a8_gemm(const void* x, const void* x_scale, const void* w,
                             const void* w_scale, const void* offsets, void* out,
                             int rows, int max_rows, int experts, int k, int n,
                             hipStream_t stream) {
    if (rows <= 0) return 0;
    const dim3 grid(experts, (max_rows + HCU_BM - 1) / HCU_BM,
                    (n + HCU_BN - 1) / HCU_BN);
    hcu_w4a8_gemm_kernel<<<grid, HCU_THREADS, 0, stream>>>(
        (const int8_t*)x, (const float*)x_scale, (const uint8_t*)w,
        (const float*)w_scale, (const int32_t*)offsets, (__hip_bfloat16*)out,
        k, n, max_rows);
    return (int)hipGetLastError();
}

extern "C" int hcu_swiglu_quant(const void* gate_up, void* act, void* act_q,
                                void* act_scale, int rows, int intermediate,
                                float clamp, hipStream_t stream) {
    if (rows <= 0) return 0;
    hcu_swiglu_quant_kernel<<<rows, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)gate_up, (__hip_bfloat16*)act, (int8_t*)act_q,
        (float*)act_scale, rows, intermediate, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_combine(const void* contrib, const void* weights, void* out,
                           int tokens, int topk, int hidden, hipStream_t stream) {
    const int total = tokens * hidden;
    if (total <= 0) return 0;
    const int blocks = (total + HCU_THREADS - 1) / HCU_THREADS;
    hcu_combine_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const float*)contrib, (const float*)weights, (__hip_bfloat16*)out,
        tokens, topk, hidden);
    return (int)hipGetLastError();
}

// IPC peer-memory helpers ---------------------------------------------------

extern "C" void* hcu_uncached_malloc(size_t bytes, int device, void* stream) {
    (void)stream;
    if (hipSetDevice(device) != hipSuccess) return nullptr;
    void* pointer = nullptr;
    if (hipExtMallocWithFlags(&pointer, bytes, hipDeviceMallocUncached) != hipSuccess)
        return nullptr;
    return pointer;
}

extern "C" void hcu_uncached_free(void* pointer, size_t bytes, int device,
                                  void* stream) {
    (void)bytes;
    (void)stream;
    (void)hipSetDevice(device);
    (void)hipFree(pointer);
}

extern "C" int hcu_ipc_export(void* pointer, void* handle) {
    return (int)hipIpcGetMemHandle(
        reinterpret_cast<hipIpcMemHandle_t*>(handle), pointer);
}

extern "C" int hcu_ipc_open(void** out, const void* handle) {
    return (int)hipIpcOpenMemHandle(
        out, *reinterpret_cast<const hipIpcMemHandle_t*>(handle),
        hipIpcMemLazyEnablePeerAccess);
}

extern "C" int hcu_ipc_close(void* pointer) {
    return (int)hipIpcCloseMemHandle(pointer);
}

__device__ __forceinline__ int hcu_load_system(const int* pointer) {
    return __scoped_atomic_load_n(const_cast<int*>(pointer), __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hcu_store_system(int* pointer, int value) {
    __scoped_atomic_store_n(pointer, value, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
}

__global__ void hcu_publish_wait_kernel(int* my_flags, int** peer_flags,
                                        int rank, int ranks, int epoch) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    hcu_store_system(my_flags + 0, epoch);
    for (int peer = 0; peer < ranks; ++peer) {
        if (peer == rank) continue;
        while (hcu_load_system(peer_flags[peer] + 0) < epoch) {
        }
    }
}

__global__ void hcu_wait_done_kernel(int* my_flags, int** peer_flags,
                                     int rank, int ranks, int epoch) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    hcu_store_system(my_flags + 1, epoch);
    for (int peer = 0; peer < ranks; ++peer) {
        if (peer == rank) continue;
        while (hcu_load_system(peer_flags[peer] + 1) < epoch) {
        }
    }
}

extern "C" int hcu_publish_wait(void* my_flags, void* peer_flags, int rank,
                                int ranks, int epoch, hipStream_t stream) {
    hcu_publish_wait_kernel<<<1, 1, 0, stream>>>(
        (int*)my_flags, (int**)peer_flags, rank, ranks, epoch);
    return (int)hipGetLastError();
}

extern "C" int hcu_wait_done(void* my_flags, void* peer_flags, int rank,
                             int ranks, int epoch, hipStream_t stream) {
    hcu_wait_done_kernel<<<1, 1, 0, stream>>>(
        (int*)my_flags, (int**)peer_flags, rank, ranks, epoch);
    return (int)hipGetLastError();
}

__global__ void hcu_gather_ids_kernel(int* const* peers, int* local,
                                      int ranks, int count) {
    const int rank = blockIdx.x;
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        local[rank * count + i] = peers[rank][i];
}

extern "C" int hcu_gather_ids(void** peers, void* local, int ranks, int count,
                              hipStream_t stream) {
    if (ranks <= 0 || count <= 0) return 0;
    hcu_gather_ids_kernel<<<ranks, 256, 0, stream>>>(
        (int* const*)peers, (int*)local, ranks, count);
    return (int)hipGetLastError();
}

__global__ void hcu_count_routes_kernel(const int* ids, int rank, int e_local,
                                        int ranks, int capacity, int topk,
                                        int* counts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = ranks * capacity * topk;
    if (idx >= total) return;
    const int expert = ids[idx];
    const int low = rank * e_local;
    if (expert >= low && expert < low + e_local)
        atomicAdd(&counts[expert - low], 1);
}

extern "C" int hcu_count_routes(const void* ids, void* counts, int rank,
                                int e_local, int ranks, int capacity,
                                int topk, hipStream_t stream) {
    const int total = ranks * capacity * topk;
    if (total <= 0) return 0;
    hcu_count_routes_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const int*)ids, rank, e_local, ranks, capacity, topk, (int*)counts);
    return (int)hipGetLastError();
}

__global__ void hcu_prefix_offsets_kernel(const int* counts, int* offsets,
                                          int* cursor, int experts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int acc = 0;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = acc;
        cursor[e] = acc;
        acc += counts[e];
    }
    offsets[experts] = acc;
}

extern "C" int hcu_prefix_offsets(const void* counts, void* offsets,
                                  void* cursor, int experts,
                                  hipStream_t stream) {
    hcu_prefix_offsets_kernel<<<1, 1, 0, stream>>>(
        (const int*)counts, (int*)offsets, (int*)cursor, experts);
    return (int)hipGetLastError();
}

__global__ void hcu_build_routes_kernel(const int* ids, int* cursor,
                                        int* route_src, int* route_token,
                                        int* route_slot, int rank, int e_local,
                                        int ranks, int capacity, int topk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = ranks * capacity * topk;
    if (idx >= total) return;
    const int expert = ids[idx];
    const int low = rank * e_local;
    if (expert < low || expert >= low + e_local) return;
    const int row = idx / topk;
    const int source = row / capacity;
    const int token = row - source * capacity;
    const int slot = idx - row * topk;
    const int pos = atomicAdd(&cursor[expert - low], 1);
    route_src[pos] = source;
    route_token[pos] = token;
    route_slot[pos] = slot;
}

extern "C" int hcu_build_routes(const void* ids, void* cursor, void* route_src,
                                void* route_token, void* route_slot, int rank,
                                int e_local, int ranks, int capacity, int topk,
                                hipStream_t stream) {
    const int total = ranks * capacity * topk;
    if (total <= 0) return 0;
    hcu_build_routes_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const int*)ids, (int*)cursor, (int*)route_src, (int*)route_token,
        (int*)route_slot, rank, e_local, ranks, capacity, topk);
    return (int)hipGetLastError();
}

__global__ void hcu_gather_rows_fp8_kernel(const __hip_bfloat16* const* peers,
                                           const int32_t* route_src,
                                           const int32_t* route_token,
                                           const int32_t* offsets, int experts,
                                           uint8_t* out, float* scale,
                                           int hidden) {
    __shared__ float smem[HCU_THREADS];
    const int total = offsets[experts];
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int tid = threadIdx.x;
        const __hip_bfloat16* src =
            peers[route_src[row]] + (int64_t)route_token[row] * hidden;
        float local = 0.0f;
        for (int i = tid; i < hidden; i += blockDim.x)
            local = fmaxf(local, fabsf(__bfloat162float(src[i])));
        smem[tid] = local;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
            __syncthreads();
        }
        const float s = (float)((double)fmaxf(smem[0], 1e-10f) / 448.0);
        if (tid == 0) scale[row] = s;
        __syncthreads();
        uint8_t* dst = out + (int64_t)row * hidden;
        for (int i = tid; i < hidden; i += blockDim.x) {
            __hip_fp8_e4m3 code(__bfloat162float(src[i]) / s);
            dst[i] = *reinterpret_cast<uint8_t*>(&code);
        }
    }
}

__global__ void hcu_scatter_contrib_kernel(float* const* peers,
                                           const __hip_bfloat16* down,
                                           const int32_t* route_src,
                                           const int32_t* route_token,
                                           const int32_t* route_slot,
                                           const int32_t* offsets, int experts,
                                           int owner, int capacity, int topk,
                                           int hidden) {
    const int total = offsets[experts];
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int tid = threadIdx.x;
        float* dst = peers[route_src[row]] +
            ((((int64_t)owner * capacity + route_token[row]) * topk +
              route_slot[row]) * hidden);
        const __hip_bfloat16* src = down + (int64_t)row * hidden;
        for (int i = tid; i < hidden; i += blockDim.x)
            dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void hcu_combine_owners_kernel(const float* contrib,
                                          const float* weights,
                                          __hip_bfloat16* out, int tokens,
                                          int topk, int hidden, int ranks,
                                          int capacity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tokens * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int h = idx % hidden;
    float value = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float owner_sum = 0.0f;
        for (int o = 0; o < ranks; ++o)
            owner_sum += contrib[((((int64_t)o * capacity + t) * topk + k) *
                                  hidden) + h];
        value += owner_sum * weights[t * topk + k];
    }
    out[idx] = __float2bfloat16(value);
}

extern "C" int hcu_gather_rows_fp8(void** peers, const void* route_src,
                                   const void* route_token, const void* offsets,
                                   int experts, void* out, void* scale,
                                   int max_routes, int hidden,
                                   hipStream_t stream) {
    if (max_routes <= 0) return 0;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_gather_rows_fp8_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16* const*)peers, (const int32_t*)route_src,
        (const int32_t*)route_token, (const int32_t*)offsets, experts,
        (uint8_t*)out, (float*)scale, hidden);
    return (int)hipGetLastError();
}

extern "C" int hcu_scatter_contrib(void** peers, const void* down,
                                   const void* route_src,
                                   const void* route_token,
                                   const void* route_slot, const void* offsets,
                                   int experts, int owner, int capacity,
                                   int topk, int hidden, int max_routes,
                                   hipStream_t stream) {
    if (max_routes <= 0) return 0;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_scatter_contrib_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (float* const*)peers, (const __hip_bfloat16*)down,
        (const int32_t*)route_src, (const int32_t*)route_token,
        (const int32_t*)route_slot, (const int32_t*)offsets, experts, owner,
        capacity, topk, hidden);
    return (int)hipGetLastError();
}

extern "C" int hcu_combine_owners(const void* contrib, const void* weights,
                                  void* out, int tokens, int topk, int hidden,
                                  int ranks, int capacity, hipStream_t stream) {
    const int total = tokens * hidden;
    if (total <= 0) return 0;
    const int blocks = (total + HCU_THREADS - 1) / HCU_THREADS;
    hcu_combine_owners_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const float*)contrib, (const float*)weights, (__hip_bfloat16*)out,
        tokens, topk, hidden, ranks, capacity);
    return (int)hipGetLastError();
}