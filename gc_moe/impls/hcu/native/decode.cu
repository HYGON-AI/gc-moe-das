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

// LDS-only workgroup barrier.  __syncthreads also orders global memory on
// HCU; the FP8 kernels only share LDS tiles between waves.
__device__ __forceinline__ void hcu_workgroup_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Weights are streamed once per expert and are not reused from L2, so ask the
// memory system for non-temporal 8-byte loads.
__device__ __forceinline__ uint2 hcu_load_stream(
        const unsigned long long* p) {
    union {
        unsigned long long u;
        uint2 v;
    } value;
    value.u = __builtin_nontemporal_load(p);
    return value.v;
}

__device__ __forceinline__ int hcu_load_system(const int* pointer) {
    return __scoped_atomic_load_n(const_cast<int*>(pointer), __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hcu_store_system(int* pointer, int value) {
    __scoped_atomic_store_n(pointer, value, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
}

// Eight bf16 values per thread: one 16 B read, one 8 B write.  Same math as
// the scalar version (bit-identical output), 27-39% faster.
__global__ void hcu_quantize_rows_fp8_kernel(const __hip_bfloat16* x,
                                             uint8_t* out, float* scale,
                                             int rows, int hidden,
                                             const int64_t* ids,
                                             int16_t* ids_all,
                                             int16_t* ids_self, int* my_flags,
                                             int rank, int id_count,
                                             int epoch) {
    // Block 0 stages the routed ids and publishes them immediately: the table
    // is a few KB, so a peer can build its routes while this rank is still
    // quantizing.  The flag says nothing about x_all; that is flag[2] below.
    if (ids != nullptr && blockIdx.x == 0) {
        for (int i = threadIdx.x; i < id_count; i += blockDim.x) {
            const int16_t v = (int16_t)ids[i];
            ids_all[i] = v;
            ids_self[rank * id_count + i] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            hcu_store_system(my_flags + 0, epoch);
        }
    }
    // One wave (64 lanes) per row: the row max is a shuffle butterfly, so the
    // kernel needs no shared memory and no barriers at all.
    const int lane = threadIdx.x & 63;
    const int rows_per_block = blockDim.x >> 6;
    const int row = blockIdx.x * rows_per_block + (threadIdx.x >> 6);
    if (row >= rows) return;
    const int vecs = hidden >> 3;
    const uint4* src =
        reinterpret_cast<const uint4*>(x + (int64_t)row * hidden);

    float local = 0.0f;
    for (int i = lane; i < vecs; i += 64) {
        const uint4 v = src[i];
        const __hip_bfloat162* p =
            reinterpret_cast<const __hip_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        local = fmaxf(local, __shfl_xor(local, off));
    const float s = (float)((double)fmaxf(local, 1e-10f) / 448.0);
    if (lane == 0) scale[row] = s;

    uint2* dst = reinterpret_cast<uint2*>(out + (int64_t)row * hidden);
    for (int i = lane; i < vecs; i += 64) {
        const uint4 v = src[i];
        const __hip_bfloat162* p =
            reinterpret_cast<const __hip_bfloat162*>(&v);
        uint2 o;
        uint8_t* ob = reinterpret_cast<uint8_t*>(&o);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            __hip_fp8_e4m3 c0(f.x / s);
            __hip_fp8_e4m3 c1(f.y / s);
            ob[2 * j] = *reinterpret_cast<const uint8_t*>(&c0);
            ob[2 * j + 1] = *reinterpret_cast<const uint8_t*>(&c1);
        }
        dst[i] = o;
    }
}

__global__ void hcu_quantize_routes_fp8_kernel(const __hip_bfloat16* x,
                                               uint8_t* out, float* scale,
                                               const int32_t* offsets,
                                               int experts, int hidden) {
    const int total = offsets[experts];
    const int vecs = hidden >> 3;
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int tid = threadIdx.x;
        const uint4* src =
            reinterpret_cast<const uint4*>(x + (int64_t)row * hidden);
        __shared__ float smem[HCU_THREADS];

        float local = 0.0f;
        for (int i = tid; i < vecs; i += blockDim.x) {
            const uint4 v = src[i];
            const __hip_bfloat162* p =
                reinterpret_cast<const __hip_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        smem[tid] = local;
        hcu_workgroup_barrier();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride)
                smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
            hcu_workgroup_barrier();
        }
        const float s = (float)((double)fmaxf(smem[0], 1e-10f) / 448.0);
        if (tid == 0) scale[row] = s;
        hcu_workgroup_barrier();

        uint2* dst =
            reinterpret_cast<uint2*>(out + (int64_t)row * hidden);
        for (int i = tid; i < vecs; i += blockDim.x) {
            const uint4 v = src[i];
            const __hip_bfloat162* p =
                reinterpret_cast<const __hip_bfloat162*>(&v);
            uint2 o;
            uint8_t* ob = reinterpret_cast<uint8_t*>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                __hip_fp8_e4m3 c0(f.x / s);
                __hip_fp8_e4m3 c1(f.y / s);
                ob[2 * j] = *reinterpret_cast<const uint8_t*>(&c0);
                ob[2 * j + 1] = *reinterpret_cast<const uint8_t*>(&c1);
            }
            dst[i] = o;
        }
    }
}

template <int MT, int STAGES, bool FUSE_L1 = false>
__global__ void hcu_fp8_gemm_kernel(const __hip_fp8_e4m3* x,
                                    const float* x_scale,
                                    const __hip_fp8_e4m3* w,
                                    const float* w_scale,
                                    const int32_t* offsets,
                                    __hip_bfloat16* out,
                                    int K, int N, float clamp) {
    const int e = blockIdx.y;
    const int nt = blockIdx.x;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) / 16;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    __shared__ float tile[16 * 32];

    for (int m0 = 0; m0 < mtiles; m0 += MT) {
        const int left = mtiles - m0;
        const int nm = left < MT ? left : MT;
        DUFragment<accumulator, 16, 16, 32, float> acc[MT][2]{};
        uint2 a[STAGES][MT]{};
        uint2 b[STAGES][2]{};

        auto load_chunk = [&](int k, uint2* a_frag, uint2* b_frag) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nm) {
                    const int row0 = start + (m0 + m) * 16;
                    int row = row0 + frag_row;
                    if (row >= end) row = end - 1;
                    a_frag[m] = *reinterpret_cast<const uint2*>(
                        x + (int64_t)row * K + k + frag_col);
                }
            }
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

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s * 32 < K) load_chunk(s * 32, a[s], b[s]);
        }
        for (int k = 0; k < K; k += 32) {
            const int next = k + (STAGES - 1) * 32;
            if (next < K) load_chunk(next, a[STAGES - 1], b[STAGES - 1]);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nm) {
                    DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> af;
                    *reinterpret_cast<uint2*>(af.x) = a[0][m];
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> bf;
                        *reinterpret_cast<uint2*>(bf.x) = b[0][n];
                        const auto c = acc[m][n];
                        du_mma_sync(acc[m][n], af, bf, c);
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {
#pragma unroll
                for (int m = 0; m < MT; ++m) a[s][m] = a[s + 1][m];
#pragma unroll
                for (int n = 0; n < 2; ++n) b[s][n] = b[s + 1][n];
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nm) {
                const int row0 = start + (m0 + m) * 16;
#pragma unroll
                for (int n = 0; n < 2; ++n)
                    du_store_matrix_sync(tile + n * 16, acc[m][n], 32,
                                         mem_row_major);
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
                            float gate = tile[r * 32 + c] * xs *
                                         w_scale[sbase + c];
                            float up = tile[r * 32 + 16 + c] * xs *
                                       w_scale[sbase + 16 + c];
                            gate = fminf(gate, clamp);
                            up = fmaxf(-clamp, fminf(clamp, up));
                            const float value =
                                (gate / (1.0f + expf(-gate))) * up;
                            out[(int64_t)row * mid_cols + col] =
                                __float2bfloat16(value);
                        }
                    }
                } else {
                    for (int idx = lane; idx < 512; idx += blockDim.x) {
                        const int r = idx / 32;
                        const int c = idx % 32;
                        const int row = row0 + r;
                        const int col = nt * 32 + c;
                        if (row < end && col < N) {
                            const float value = tile[idx] * x_scale[row] *
                                                w_scale[(int64_t)e * N + col];
                            out[(int64_t)row * N + col] =
                                __float2bfloat16(value);
                        }
                    }
                }
                hcu_workgroup_barrier();
            }
        }
    }
}

// LDS-staged B weights.  Each K64 block loads two 1KB contiguous weight
// tiles with 16-byte global loads, then the MMA consumes fragments from LDS.
template <bool FUSE_L1>
__global__ void hcu_fp8_gemm_lds_kernel(const __hip_fp8_e4m3* x,
                                        const float* x_scale,
                                        const __hip_fp8_e4m3* w,
                                        const float* w_scale,
                                        const int32_t* offsets,
                                        __hip_bfloat16* out,
                                        int K, int N, float clamp) {
    const int e = blockIdx.y;
    const int nt = blockIdx.x;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) >> 4;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int kblocks = K >> 6;
    __shared__ uint8_t lds_b[2][2][1024];
    __shared__ float tile[16 * 32];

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

// Grouped FP8 GEMM: per-token activation scale and one FP32 weight scale per
// (output channel, K128 group).  The MMA accumulator is flushed into an FP32
// total at every 128-element group boundary.
__global__ void hcu_fp8_gemm_grouped_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N) {
    const int e = blockIdx.y;
    const int nt = blockIdx.x;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) >> 4;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int groups = K >> 7;
    __shared__ float tile[16 * 32];

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        DUFragment<accumulator, 16, 16, 32, float> total[2]{};
        uint2 a_cur;
        uint2 a_next;
        uint2 b_cur[2];
        uint2 b_next[2];

        auto load_chunk = [&](int k, uint2& af, uint2* bf) {
            af = *reinterpret_cast<const uint2*>(
                x + (int64_t)(row0 + frag_row) * K + k + frag_col);
            const int64_t base =
                (((int64_t)e * ntiles + nt * 2) * ktiles + (k >> 5)) * 512;
            bf[0] = hcu_load_stream(reinterpret_cast<const unsigned long long*>(
                w + base + frag_row * 32 + frag_col));
            bf[1] = hcu_load_stream(reinterpret_cast<const unsigned long long*>(
                w + base + (int64_t)ktiles * 512 +
                frag_row * 32 + frag_col));
        };
        auto do_mma = [&](const uint2& af, const uint2* bf) {
            DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3, row_major> a;
            *reinterpret_cast<uint2*>(a.x) = af;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                DUFragment<matrix_b, 16, 16, 32, __hip_fp8_e4m3, col_major> b;
                *reinterpret_cast<uint2*>(b.x) = bf[n];
                const auto c = acc[n];
                du_mma_sync(acc[n], a, b, c);
            }
        };

        load_chunk(0, a_cur, b_cur);
        for (int g = 0; g < groups; ++g) {
            acc[0] = DUFragment<accumulator, 16, 16, 32, float>{};
            acc[1] = DUFragment<accumulator, 16, 16, 32, float>{};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int next = (g << 7) + (kk << 5) + 32;
                const int load_k = next < K ? next : K - 32;
                load_chunk(load_k, a_next, b_next);
                do_mma(a_cur, b_cur);
                a_cur = a_next;
                b_cur[0] = b_next[0];
                b_cur[1] = b_next[1];
            }
            const int col = nt * 32 + (lane >> 4);
            const int64_t sbase = ((int64_t)e * groups + g) * N + col;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    total[n].x[i] += acc[n].x[i] *
                        w_scale[sbase + n * 16 + i * 4];
            }
        }

#pragma unroll
        for (int n = 0; n < 2; ++n)
            du_store_matrix_sync(tile + n * 16, total[n], 32, mem_row_major);
        hcu_workgroup_barrier();
        for (int idx = lane; idx < 512; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int row = row0 + r;
            const int col = nt * 32 + c;
            if (row < end) {
                const float value = tile[idx] * x_scale[row];
                out[(int64_t)row * N + col] = __float2bfloat16(value);
            }
        }
        hcu_workgroup_barrier();
    }
}

// LDS-staged variant of the grouped-scale GEMM.
__global__ void hcu_fp8_gemm_grouped_lds_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N) {
    const int e = blockIdx.y;
    const int nt = blockIdx.x;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int lane = threadIdx.x;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
    const int mtiles = (end - start + 15) >> 4;
    const int ntiles = N >> 4;
    const int ktiles = K >> 5;
    const int kblocks = K >> 6;
    const int groups = K >> 7;
    __shared__ uint8_t lds_b[2][2][1024];
    __shared__ float tile[16 * 32];

    for (int m0 = 0; m0 < mtiles; ++m0) {
        const int row0 = start + (m0 << 4);
        DUFragment<accumulator, 16, 16, 32, float> acc[2]{};
        DUFragment<accumulator, 16, 16, 32, float> total[2]{};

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

        for (int g = 0; g < groups; ++g) {
            acc[0] = DUFragment<accumulator, 16, 16, 32, float>{};
            acc[1] = DUFragment<accumulator, 16, 16, 32, float>{};
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kb = g * 2 + b;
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
                            lds_b[buf][n] + c * 512 + frag_row * 32 +
                            frag_col);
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
            const int col = nt * 32 + (lane >> 4);
            const int64_t sbase = ((int64_t)e * groups + g) * N + col;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    total[n].x[i] += acc[n].x[i] *
                        w_scale[sbase + n * 16 + i * 4];
            }
        }

#pragma unroll
        for (int n = 0; n < 2; ++n)
            du_store_matrix_sync(tile + n * 16, total[n], 32, mem_row_major);
        hcu_workgroup_barrier();
        for (int idx = lane; idx < 512; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int row = row0 + r;
            const int col = nt * 32 + c;
            if (row < end) {
                const float value = tile[idx] * x_scale[row];
                out[(int64_t)row * N + col] = __float2bfloat16(value);
            }
        }
        hcu_workgroup_barrier();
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
        hcu_workgroup_barrier();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
            hcu_workgroup_barrier();
        }
        const float s = (float)((double)fmaxf(smem[0], 1e-10f) / 448.0);
        if (tid == 0) act_scale[row] = s;
        hcu_workgroup_barrier();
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
        hcu_workgroup_barrier();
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
    hcu_workgroup_barrier();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        hcu_workgroup_barrier();
    }
    const float amax = fmaxf(smem[0], 1e-4f);
    const float s = (float)((double)amax / 127.0);
    if (tid == 0) scale[row] = s;
    hcu_workgroup_barrier();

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
        hcu_workgroup_barrier();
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
        hcu_workgroup_barrier();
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
    hcu_workgroup_barrier();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        hcu_workgroup_barrier();
    }
    const float amax = fmaxf(smem[0], 1e-4f);
    const float s = (float)((double)amax / 127.0);
    if (tid == 0) act_scale[row] = s;
    hcu_workgroup_barrier();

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
    if (hidden & 7) return 2;
    constexpr int kRowsPerBlock = HCU_THREADS / 64;
    hcu_quantize_rows_fp8_kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock,
                                   HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (uint8_t*)out, (float*)scale, rows, hidden,
        nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
    return (int)hipGetLastError();
}

// Same kernel with the id staging block enabled, so the publish overlaps with
// the quantization that follows inside the same launch.
extern "C" int hcu_quantize_rows_fp8_ids(
        const void* x, void* out, void* scale, int rows, int hidden,
        const void* ids, void* ids_all, void* ids_self, void* my_flags,
        int rank, int tokens, int topk, int epoch, hipStream_t stream) {
    if (rows <= 0) return 0;
    if (hidden & 7) return 2;
    constexpr int kRowsPerBlock = HCU_THREADS / 64;
    hcu_quantize_rows_fp8_kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock,
                                   HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (uint8_t*)out, (float*)scale, rows, hidden,
        (const int64_t*)ids, (int16_t*)ids_all, (int16_t*)ids_self,
        (int*)my_flags, rank, tokens * topk, epoch);
    return (int)hipGetLastError();
}

extern "C" int hcu_quantize_routes_fp8(const void* x, void* out, void* scale,
                                       const void* offsets, int experts,
                                       int max_routes, int hidden,
                                       hipStream_t stream) {
    if (max_routes <= 0) return 0;
    if (hidden & 7) return 2;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_quantize_routes_fp8_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (uint8_t*)out, (float*)scale,
        (const int32_t*)offsets, experts, hidden);
    return (int)hipGetLastError();
}

template <int MT, int STAGES, bool FUSE_L1 = false>
static int hcu_fp8_gemm_launch(const void* x, const void* x_scale,
                               const void* w, const void* w_scale,
                               const void* offsets, void* out,
                               int experts, int k, int n, float clamp,
                               hipStream_t stream) {
    if (experts <= 0 || n <= 0) return 0;
    const dim3 grid((n + 31) / 32, experts);
    hcu_fp8_gemm_kernel<MT, STAGES, FUSE_L1>
        <<<grid, HCU_MMA_THREADS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm(const void* x, const void* x_scale, const void* w,
                            const void* w_scale, const void* offsets, void* out,
                            int experts, int k, int n, hipStream_t stream) {
    return hcu_fp8_gemm_launch<4, 2>(x, x_scale, w, w_scale, offsets, out,
                                     experts, k, n, 0.0f, stream);
}

#include "buf_load.cuh"
#include "reg.cuh"
#include "reg_n32_sk.cuh"
#include "reg_n64.cuh"
#include "reg_n128.cuh"
#include "reg_n128_mt3i.cuh"
#include "persist_fast.cuh"
#include "persist_reg.cuh"

extern "C" int hcu_fp8_gemm_l1(const void* x, const void* x_scale, const void* w,
                               const void* w_scale, const void* offsets, void* out,
                               int experts, int k, int n, float clamp,
                               hipStream_t stream) {
    return hcu_fp8_gemm_launch<1, 2, true>(x, x_scale, w, w_scale, offsets, out,
                                           experts, k, n, clamp, stream);
}

template <bool FUSE_L1>
static int hcu_fp8_gemm_lds_launch(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 63)) return 0;
    const dim3 grid(n / 32, experts);
    hcu_fp8_gemm_lds_kernel<FUSE_L1><<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_lds(const void* x, const void* x_scale,
                                const void* w, const void* w_scale,
                                const void* offsets, void* out,
                                int experts, int k, int n,
                                hipStream_t stream) {
    return hcu_fp8_gemm_lds_launch<false>(x, x_scale, w, w_scale, offsets, out,
                                          experts, k, n, 0.0f, stream);
}

extern "C" int hcu_fp8_gemm_l1_lds(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    return hcu_fp8_gemm_lds_launch<true>(x, x_scale, w, w_scale, offsets, out,
                                         experts, k, n, clamp, stream);
}

extern "C" int hcu_fp8_gemm_small(const void* x, const void* x_scale,
                                  const void* w, const void* w_scale,
                                  const void* offsets, void* out,
                                  int experts, int k, int n,
                                  hipStream_t stream) {
    return hcu_fp8_gemm_launch<1, 2>(x, x_scale, w, w_scale, offsets, out,
                                     experts, k, n, 0.0f, stream);
}

extern "C" int hcu_fp8_gemm_grouped(const void* x, const void* x_scale,
                                    const void* w, const void* w_scale,
                                    const void* offsets, void* out,
                                    int experts, int k, int n,
                                    hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 127)) return 0;
    const dim3 grid((n + 31) / 32, experts);
    hcu_fp8_gemm_grouped_kernel<<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n);
    return (int)hipGetLastError();
}

extern "C" int hcu_fp8_gemm_grouped_lds(const void* x, const void* x_scale,
                                        const void* w, const void* w_scale,
                                        const void* offsets, void* out,
                                        int experts, int k, int n,
                                        hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 127)) return 0;
    const dim3 grid((n + 31) / 32, experts);
    hcu_fp8_gemm_grouped_lds_kernel<<<grid, HCU_MMA_THREADS, 0, stream>>>(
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

__global__ void hcu_wait_done_kernel(int* my_flags, int** peer_flags,
                                     int rank, int ranks, int epoch) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        hcu_store_system(my_flags + 1, epoch);
    }
    const int peer = threadIdx.x;
    if (peer < ranks && peer != rank) {
        while (hcu_load_system(peer_flags[peer] + 1) < epoch) {
        }
    }
}

extern "C" int hcu_wait_done(void* my_flags, void* peer_flags, int rank,
                             int ranks, int epoch, hipStream_t stream) {
    hcu_wait_done_kernel<<<1, ranks, 0, stream>>>(
        (int*)my_flags, (int**)peer_flags, rank, ranks, epoch);
    return (int)hipGetLastError();
}

// Degenerate path (tokens == 0): the quantize kernel is skipped, so the id flag
// still has to advance or a peer's route build would spin forever.
__global__ void hcu_publish_empty_kernel(int* my_flags, int epoch) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        hcu_store_system(my_flags + 0, epoch);
    }
}

extern "C" int hcu_publish_empty(void* my_flags, int epoch,
                                 hipStream_t stream) {
    hcu_publish_empty_kernel<<<1, 1, 0, stream>>>((int*)my_flags, epoch);
    return (int)hipGetLastError();
}

// Announce that this rank's activations are written, pull the peers' id slices
// and build the route list -- one block, one launch.  Enqueued after the
// quantization, so flag[2] here means "x_all is complete"; the dispatch waits on
// it per source, which keeps a global barrier off the critical path.
__global__ void hcu_route_build_kernel(int16_t* ids_g, int* my_flags,
                                       int* counts, int* offsets,
                                       int* route_src, int* route_token,
                                       int* route_slot, int rank, int e_local,
                                       int ranks, int capacity, int topk,
                                       int16_t* const* peer_ids,
                                       int* const* peer_flags, int count,
                                       int epoch) {
    __shared__ int hist[512];
    const int tid = threadIdx.x;
    if (tid == 0) {
        __threadfence_system();
        hcu_store_system(my_flags + 2, epoch);
    }
    // One thread per remote source waits for its id table (published during
    // that peer's quantization), then the block copies the slices in parallel.
    if (tid < ranks && tid != rank) {
        while (hcu_load_system(peer_flags[tid] + 0) < epoch) {
        }
    }
    __syncthreads();
    if (count > 0) {
        // 16 B vectors: one block then moves a peer slice in a handful of
        // loads instead of 12 dependent 2 B loads per thread.
        if ((count & 7) == 0) {
            const int vecs = count >> 3;
            for (int i = tid; i < ranks * vecs; i += blockDim.x) {
                const int src = i / vecs;
                if (src == rank) continue;
                const int off = (i - src * vecs) << 3;
                *reinterpret_cast<uint4*>(ids_g + src * count + off) =
                    *reinterpret_cast<const uint4*>(peer_ids[src] + off);
            }
        } else {
            for (int i = tid; i < ranks * count; i += blockDim.x) {
                const int src = i / count;
                if (src == rank) continue;
                const int off = i - src * count;
                ids_g[src * count + off] = peer_ids[src][off];
            }
        }
    }
    __syncthreads();
    if (count <= 0) return;
    const int16_t* ids = ids_g;
    const int low = rank * e_local;
    for (int e = tid; e < e_local; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    const int total = ranks * capacity * topk;
    for (int i = tid; i < total; i += blockDim.x) {
        const int expert = ids[i];
        if (expert >= low && expert < low + e_local)
            atomicAdd(&hist[expert - low], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < e_local; ++e) {
            const int c = hist[e];
            counts[e] = c;
            offsets[e] = acc;
            hist[e] = acc;
            acc += c;
        }
        offsets[e_local] = acc;
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int expert = ids[i];
        if (expert < low || expert >= low + e_local) continue;
        const int row = i / topk;
        const int source = row / capacity;
        const int token = row - source * capacity;
        const int slot = i - row * topk;
        const int pos = atomicAdd(&hist[expert - low], 1);
        route_src[pos] = source;
        route_token[pos] = token;
        route_slot[pos] = slot;
    }
}

extern "C" int hcu_route_build(void* ids_g, void* my_flags, void* counts,
                               void* offsets, void* route_src,
                               void* route_token, void* route_slot, int rank,
                               int e_local, int ranks, int capacity, int topk,
                               void* peer_ids, void* peer_flags, int count,
                               int epoch, hipStream_t stream) {
    if (ranks <= 0) return 0;
    if (e_local > 512) return 2;   // shared histogram is sized for this
    hcu_route_build_kernel<<<1, 256, 0, stream>>>(
        (int16_t*)ids_g, (int*)my_flags, (int*)counts, (int*)offsets,
        (int*)route_src, (int*)route_token, (int*)route_slot, rank, e_local,
        ranks, capacity, topk, (int16_t* const*)peer_ids,
        (int* const*)peer_flags, count, epoch);
    return (int)hipGetLastError();
}

__global__ void hcu_gather_rows_q_kernel(const uint8_t* const* peers,
                                         const float* const* peer_scale,
                                         const int32_t* route_src,
                                         const int32_t* route_token,
                                         const int32_t* offsets, int experts,
                                         uint8_t* out, float* scale,
                                         int hidden, int* const* peer_flags,
                                         int epoch) {
    const int total = offsets[experts];
    const int vecs = hidden >> 4;
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int src = route_src[row];
        const int token = route_token[row];
        // Only this peer's quantization gates these rows, so a slow rank no
        // longer delays the whole dispatch.  The flag is almost always already
        // set, so probe it with a plain load and only fall back to the
        // system-scope acquire loop when it is not (a stale read is always
        // smaller than epoch, so the fallback is still correct).
        if (threadIdx.x == 0) {
            const volatile int* ready = peer_flags[src] + 2;
            if (*ready < epoch) {
                while (hcu_load_system(peer_flags[src] + 2) < epoch) {
                }
            }
        }
        __syncthreads();
        const uint4* s = reinterpret_cast<const uint4*>(
            peers[src] + (int64_t)token * hidden);
        uint4* d = reinterpret_cast<uint4*>(out + (int64_t)row * hidden);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) d[i] = s[i];
        if (threadIdx.x == 0) scale[row] = peer_scale[src][token];
    }
}

__global__ void hcu_scatter_contrib_kernel(__hip_bfloat16* const* peers,
                                           const __hip_bfloat16* down,
                                           const int32_t* route_src,
                                           const int32_t* route_token,
                                           const int32_t* route_slot,
                                           const int32_t* offsets, int experts,
                                           int owner, int capacity, int topk,
                                           int hidden) {
    const int total = offsets[experts];
    const int vecs = hidden >> 3;
    for (int row = blockIdx.x; row < total; row += gridDim.x) {
        const int tid = threadIdx.x;
        __hip_bfloat16* dst = peers[route_src[row]] +
            ((((int64_t)owner * capacity + route_token[row]) * topk +
              route_slot[row]) * hidden);
        const uint4* src =
            reinterpret_cast<const uint4*>(down + (int64_t)row * hidden);
        uint4* dstv = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < vecs; i += blockDim.x)
            dstv[i] = src[i];
    }
}

__global__ void hcu_combine_owners_kernel(const __hip_bfloat16* contrib,
                                          const int16_t* ids,
                                          const float* weights,
                                          __hip_bfloat16* out, int tokens,
                                          int topk, int hidden, int ranks,
                                          int local_experts, int capacity) {
    const int total = tokens * hidden;
    const int vecs = total >> 3;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < vecs;
         v += gridDim.x * blockDim.x) {
        const int base = v << 3;
        const int t = base / hidden;
        const int h = base - t * hidden;
        float acc[8] = {};
        for (int k = 0; k < topk; ++k) {
            const int expert = ids[t * topk + k];
            if (expert < 0) continue;
            const int owner = expert / local_experts;
            if (owner >= ranks) continue;
            const __hip_bfloat16* p =
                contrib + (((int64_t)owner * capacity + t) * topk + k) *
                              hidden + h;
            const __hip_bfloat162* p2 =
                reinterpret_cast<const __hip_bfloat162*>(p);
            const float w = weights[t * topk + k];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                acc[2 * j] += f.x * w;
                acc[2 * j + 1] += f.y * w;
            }
        }
        uint4 o;
        __hip_bfloat162* o2 = reinterpret_cast<__hip_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __hip_bfloat162 t;
            t.x = __float2bfloat16(acc[2 * j]);
            t.y = __float2bfloat16(acc[2 * j + 1]);
            o2[j] = t;
        }
        *reinterpret_cast<uint4*>(out + base) = o;
    }
}

extern "C" int hcu_gather_rows_q(void** peers, void** peer_scale,
                                 const void* route_src, const void* route_token,
                                 const void* offsets, int experts, void* out,
                                 void* scale, int max_routes, int hidden,
                                 void* peer_flags, int epoch,
                                 hipStream_t stream) {
    if (max_routes <= 0 || (hidden & 15)) return 0;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_gather_rows_q_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const uint8_t* const*)peers, (const float* const*)peer_scale,
        (const int32_t*)route_src, (const int32_t*)route_token,
        (const int32_t*)offsets, experts, (uint8_t*)out, (float*)scale,
        hidden, (int* const*)peer_flags, epoch);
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
        (__hip_bfloat16* const*)peers, (const __hip_bfloat16*)down,
        (const int32_t*)route_src, (const int32_t*)route_token,
        (const int32_t*)route_slot, (const int32_t*)offsets, experts, owner,
        capacity, topk, hidden);
    return (int)hipGetLastError();
}

extern "C" int hcu_combine_owners(const void* contrib, const void* ids,
                                  const void* weights, void* out, int tokens,
                                  int topk, int hidden, int ranks,
                                  int local_experts, int capacity,
                                  hipStream_t stream) {
    const int total = tokens * hidden;
    if (total <= 0) return 0;
    const int vecs = total >> 3;
    const int blocks = (vecs + HCU_THREADS - 1) / HCU_THREADS;
    hcu_combine_owners_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)contrib, (const int16_t*)ids,
        (const float*)weights,
        (__hip_bfloat16*)out, tokens, topk, hidden, ranks, local_experts,
        capacity);
    return (int)hipGetLastError();
}