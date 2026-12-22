// Native HCU (gfx938) MoE decode kernels.
//
// Compiled at first use by loader.py with hipcc and launched from moe.py
// through ctypes.  The projections use the DTK du_mma FP8 MMA builtins
// (16x16x32).  A decode is eight kernels on the N64 path, nine when the N128
// L2 keeps the separate scatter:
//
//   quantize_rows_fp8_ids   input rows -> fp8 codes + per-row scale; block 0
//                           also stages the local id block and publishes it
//                           (flag[0]), so the id exchange overlaps with the
//                           quantization that follows in the same launch
//   route_build             publish the activations (flag[2]), pull the peers'
//                           id slices, then histogram / prefix / emit routes
//   dispatch_rows_fp8       pull the routed fp8 rows and their scales, waiting
//                           per source on that source's flag[2]
//   hcu_gemm_l1_*           gate/up FP8 MMA, SwiGLU epilogue when fused
//   quantize_routes_fp8     routed activations -> fp8 + per-row scale
//   hcu_gemm_l2_*           down FP8 MMA; the N64 variant writes every row
//                           straight into the source rank's contribution buffer
//   wait_done               all owners' contributions are visible (flag[1])
//   combine_owners          weighted sum of the top-k contributions -> bf16 y
//
// Readiness is carried by three per-rank epoch flags rather than one barrier:
// 0 = id table, 1 = contributions, 2 = local activations.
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
//
// One 64-lane wave per row; the row max is a shuffle butterfly, so the
// quantization needs no shared memory and no barriers.
__device__ __forceinline__ void hcu_quantize_row_fp8(
        const __hip_bfloat16* x, uint8_t* out, float* scale, int row,
        int hidden, int lane) {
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

// Standalone quantization kernel used by the non-MXFP4 path, with the option
// to stage and publish the routed ids in block 0.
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
    const int lane = threadIdx.x & 63;
    const int rows_per_block = blockDim.x >> 6;
    const int row = blockIdx.x * rows_per_block + (threadIdx.x >> 6);
    if (row < rows)
        hcu_quantize_row_fp8(x, out, scale, row, hidden, lane);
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
__global__ void hcu_gemm_l2_kernel(const __hip_fp8_e4m3* x,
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
#include "fp4.cuh"
#include "gemm_n32.cuh"
#include "gemm_n32_sk.cuh"
#include "gemm_n64.cuh"
#include "gemm_n128.cuh"
#include "gemm_matload.cuh"
#include "gemm_n128_mt3i.cuh"

extern "C" int hcu_gemm_l1(const void* x, const void* x_scale, const void* w,
                               const void* w_scale, const void* offsets, void* out,
                               int experts, int k, int n, float clamp,
                               hipStream_t stream) {
    return hcu_fp8_gemm_launch<1, 2, true>(x, x_scale, w, w_scale, offsets, out,
                                           experts, k, n, clamp, stream);
}

template <bool FUSE_L1>
static int hcu_gemm_l2_launch(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    if (experts <= 0 || n <= 0 || (k & 63)) return 0;
    const dim3 grid(n / 32, experts);
    hcu_gemm_l2_kernel<FUSE_L1><<<grid, HCU_MMA_THREADS, 0, stream>>>(
        (const __hip_fp8_e4m3*)x, (const float*)x_scale,
        (const __hip_fp8_e4m3*)w, (const float*)w_scale,
        (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp);
    return (int)hipGetLastError();
}

extern "C" int hcu_gemm_l2(const void* x, const void* x_scale,
                                const void* w, const void* w_scale,
                                const void* offsets, void* out,
                                int experts, int k, int n,
                                hipStream_t stream) {
    return hcu_gemm_l2_launch<false>(x, x_scale, w, w_scale, offsets, out,
                                          experts, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l1_lds(const void* x, const void* x_scale,
                                   const void* w, const void* w_scale,
                                   const void* offsets, void* out,
                                   int experts, int k, int n, float clamp,
                                   hipStream_t stream) {
    return hcu_gemm_l2_launch<true>(x, x_scale, w, w_scale, offsets, out,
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
__global__ void hcu_publish_ids_empty_kernel(int* my_flags, int epoch) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        hcu_store_system(my_flags + 0, epoch);
    }
}

extern "C" int hcu_publish_ids_empty(void* my_flags, int epoch,
                                 hipStream_t stream) {
    hcu_publish_ids_empty_kernel<<<1, 1, 0, stream>>>((int*)my_flags, epoch);
    return (int)hipGetLastError();
}

// Announce that this rank's activations are written, pull the peers' id slices
// and build the route list -- one block, one launch.  Enqueued after the
// quantization, so flag[2] here means "x_all is complete"; the dispatch waits on
// it per source, which keeps a global barrier off the critical path.
// Fused-EPLB lookup: logical expert -> physical slot for a route.  The key
// (token*topk + slot + source rank) is known to every rank, so the copy picked
// for a route is the same whichever rank evaluates it.  `meta` is the compact
// `[heads[E_logical] | uint16 slots[P]]` table from build_eplb_metas.
//
// The HCU planner caps copies at two, so the common cnt==1/2 cases avoid the
// integer modulo; `split_copies` lets a replicated expert stay on its primary
// copy when its global route count fits in a single weight pass.
__device__ __forceinline__ int hcu_eplb_slot(
        const int32_t* meta, int num_logical, int logical, int key,
        bool split_copies) {
    const uint32_t head = (uint32_t)meta[logical];
    const int cnt = (int)(head >> 16);
    const int base = (int)(head & 0xffffu);
    int off = 0;
    if (split_copies && cnt > 1) {
        if (cnt == 2) off = key & 1;
        else off = key % cnt;
    }
    const int idx = base + off;
    const uint32_t word = (uint32_t)meta[num_logical + (idx >> 1)];
    return (int)((word >> ((idx & 1) * 16)) & 0xffffu);
}

__device__ __forceinline__ int hcu_eplb_phys(const int32_t* meta, int num_logical,
                                             int logical, int key) {
    return hcu_eplb_slot(meta, num_logical, logical, key, true);
}

__device__ __forceinline__ int hcu_eplb_slot_policy(
        const int32_t* meta, int num_logical, int logical, int key,
        const int* split) {
    return hcu_eplb_slot(meta, num_logical, logical, key,
                         split == nullptr || split[logical] != 0);
}

// Wait for every peer's id slice, then copy them into ids_g.  The local slice
// is already staged at rank * count.
__device__ __forceinline__ void hcu_gather_peer_ids(
        int16_t* ids_g, int16_t* const* peer_ids, int* const* peer_flags,
        int rank, int ranks, int count, int epoch, int tid) {
    // One thread per remote source waits for its id table (published during
    // that peer's quantization), then the block copies the slices in parallel.
    if (tid < ranks && tid != rank) {
        while (hcu_load_system(peer_flags[tid] + 0) < epoch) {
        }
    }
    __syncthreads();
    if (count <= 0) return;
    // 16 B vectors: one block then moves a peer slice in a handful of loads
    // instead of 12 dependent 2 B loads per thread.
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
    __syncthreads();
}

// Map a route's logical expert to a local expert index, or -1 when it is not
// handled by this rank.
__device__ __forceinline__ int hcu_route_local(
        int expert, int i, int rows_per_rank, int topk, int low,
        int e_local, const int32_t* eplb_meta, int num_logical,
        const int* eplb_split) {
    if (eplb_meta != nullptr) {
        if (expert < 0 || expert >= num_logical) return -1;
        const int row = i / topk;
        const int source = row / rows_per_rank;
        const int token = row - source * rows_per_rank;
        const int slot = i - row * topk;
        const int phy = hcu_eplb_slot_policy(
            eplb_meta, num_logical, expert, token * topk + slot + source,
            eplb_split);
        if (phy < low || phy >= low + e_local) return -1;
        return phy - low;
    }
    if (expert < low || expert >= low + e_local) return -1;
    return expert - low;
}

__device__ __forceinline__ void hcu_zero_route_workspace(
        int* counts, int* offsets, int e_local, int tid) {
    for (int e = tid; e <= e_local; e += blockDim.x) {
        if (e < e_local) counts[e] = 0;
        offsets[e] = 0;
    }
}

// Build the local route table from the gathered id table.  Shared hist is
// sized for 512 local experts by the callers.
__device__ __forceinline__ void hcu_build_route_table(
        const int16_t* ids, int* counts, int* offsets, int* route_src,
        int* route_token, int* route_slot, int* hist, int rank, int e_local,
        int ranks, int rows_per_rank, int topk, const int32_t* eplb_meta,
        int num_logical, const int* eplb_split, int tid) {
    const int low = rank * e_local;
    for (int e = tid; e < e_local; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    const int total = ranks * rows_per_rank * topk;
    for (int i = tid; i < total; i += blockDim.x) {
        const int local = hcu_route_local(
            ids[i], i, rows_per_rank, topk, low, e_local, eplb_meta,
            num_logical, eplb_split);
        if (local >= 0) atomicAdd(&hist[local], 1);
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
        const int local = hcu_route_local(
            ids[i], i, rows_per_rank, topk, low, e_local, eplb_meta,
            num_logical, eplb_split);
        if (local < 0) continue;
        const int row = i / topk;
        const int source = row / rows_per_rank;
        const int token = row - source * rows_per_rank;
        const int slot = i - row * topk;
        const int pos = atomicAdd(&hist[local], 1);
        route_src[pos] = source;
        route_token[pos] = token;
        route_slot[pos] = slot;
    }
}

// Announce that this rank's activations are written, pull the peers' id slices
// and build the route list -- one block, one launch.  Enqueued after the
// quantization, so flag[2] here means "x_all is complete"; the dispatch waits
// on it per source, which keeps a global barrier off the critical path.
__global__ void hcu_route_build_kernel(int16_t* ids_g, int* my_flags,
                                       int* counts, int* offsets,
                                       int* route_src, int* route_token,
                                       int* route_slot, int rank, int e_local,
                                       int ranks, int capacity, int topk,
                                       int16_t* const* peer_ids,
                                       int* const* peer_flags, int count,
                                       int epoch, const int32_t* eplb_meta,
                                       int num_logical) {
    __shared__ int hist[512];
    const int tid = threadIdx.x;
    if (tid == 0) {
        __threadfence_system();
        hcu_store_system(my_flags + 2, epoch);
    }
    hcu_gather_peer_ids(ids_g, peer_ids, peer_flags, rank, ranks, count,
                        epoch, tid);
    if (count <= 0) {
        // Empty batch: publish zero counts/offsets so dispatch, the GEMMs and
        // scatter see an empty route list instead of stale workspace contents.
        hcu_zero_route_workspace(counts, offsets, e_local, tid);
        return;
    }
    hcu_build_route_table(ids_g, counts, offsets, route_src, route_token,
                          route_slot, hist, rank, e_local, ranks, capacity,
                          topk, eplb_meta, num_logical, nullptr, tid);
}

extern "C" int hcu_route_build(void* ids_g, void* my_flags, void* counts,
                               void* offsets, void* route_src,
                               void* route_token, void* route_slot, int rank,
                               int e_local, int ranks, int capacity, int topk,
                               void* peer_ids, void* peer_flags, int count,
                               int epoch, const void* eplb_meta, int num_logical,
                               hipStream_t stream) {
    if (ranks <= 0) return 0;
    if (e_local > 512) return 2;   // shared histogram is sized for this
    hcu_route_build_kernel<<<1, 256, 0, stream>>>(
        (int16_t*)ids_g, (int*)my_flags, (int*)counts, (int*)offsets,
        (int*)route_src, (int*)route_token, (int*)route_slot, rank, e_local,
        ranks, capacity, topk, (int16_t* const*)peer_ids,
        (int* const*)peer_flags, count, epoch, (const int32_t*)eplb_meta,
        num_logical);
    return (int)hipGetLastError();
}

// Fused input quantization + id staging + route construction for MXFP4.
//
// Block 0 stages and publishes the id table, waits for the peers' id tables
// and builds the route list; blocks 1..gridDim.x-1 quantize the input rows in
// parallel with that route build.  The last quantize block to finish publishes
// flag[2] (activations written) after a system-scope fence; flags[3] is the
// completion counter and is reset by that block for the next epoch.
//
// With EPLB, block 0 also counts global routes per logical expert and keeps a
// replicated expert on its primary copy when the count fits one weight pass;
// the per-route combine owner is precomputed here once for the whole token.
__global__ void hcu_quantize_route_fp8_kernel(
        const __hip_bfloat16* x, uint8_t* out, float* scale,
        int rows, int hidden, const int64_t* ids,
        int16_t* ids_all, int16_t* ids_g, int* my_flags,
        int* counts, int* offsets, int* route_src, int* route_token,
        int* route_slot, int16_t* route_owner, int rank, int e_local,
        int ranks, int topk, int16_t* const* peer_ids,
        int* const* peer_flags, int epoch, const int32_t* eplb_meta,
        int num_logical) {
    __shared__ int hist[512];
    __shared__ int eplb_split[512];
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        if (rows <= 0) {
            if (tid == 0) {
                __threadfence_system();
                hcu_store_system(my_flags + 0, epoch);
                hcu_store_system(my_flags + 2, epoch);
            }
            hcu_zero_route_workspace(counts, offsets, e_local, tid);
            return;
        }
        const int id_count = rows * topk;
        for (int i = tid; i < id_count; i += blockDim.x) {
            const int16_t v = (int16_t)ids[i];
            ids_all[i] = v;
            ids_g[rank * id_count + i] = v;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            hcu_store_system(my_flags + 0, epoch);
        }
        hcu_gather_peer_ids(ids_g, peer_ids, peer_flags, rank, ranks,
                            id_count, epoch, tid);
        const int* split = nullptr;
        if (eplb_meta != nullptr && num_logical <= 512) {
            constexpr int kSplitThreshold = 32;
            for (int e = tid; e < num_logical; e += blockDim.x)
                eplb_split[e] = 0;
            __syncthreads();
            const int total = ranks * id_count;
            for (int i = tid; i < total; i += blockDim.x) {
                const int expert = ids_g[i];
                if (expert < 0 || expert >= num_logical) continue;
                const uint32_t head = (uint32_t)eplb_meta[expert];
                if ((int)(head >> 16) > 1)
                    atomicAdd(&eplb_split[expert], 1);
            }
            __syncthreads();
            for (int e = tid; e < num_logical; e += blockDim.x)
                eplb_split[e] =
                    eplb_split[e] > kSplitThreshold ? 1 : 0;
            __syncthreads();
            split = eplb_split;
        }
        if (route_owner != nullptr) {
            for (int i = tid; i < id_count; i += blockDim.x) {
                const int expert = (int)ids[i];
                int owner = -1;
                if (expert >= 0) {
                    if (eplb_meta != nullptr) {
                        if (expert < num_logical) {
                            const int phy = hcu_eplb_slot_policy(
                                eplb_meta, num_logical, expert, i + rank,
                                split);
                            owner = phy / e_local;
                        }
                    } else {
                        owner = expert / e_local;
                    }
                    if (owner >= ranks) owner = -1;
                }
                route_owner[i] = (int16_t)owner;
            }
        }
        hcu_build_route_table(ids_g, counts, offsets, route_src, route_token,
                              route_slot, hist, rank, e_local, ranks, rows,
                              topk, eplb_meta, num_logical, split, tid);
        return;
    }
    // Quantize blocks: one wave (64 lanes) per row, no shared memory needed.
    const int lane = threadIdx.x & 63;
    const int rows_per_block = blockDim.x >> 6;
    const int row = (blockIdx.x - 1) * rows_per_block + (threadIdx.x >> 6);
    if (row < rows)
        hcu_quantize_row_fp8(x, out, scale, row, hidden, lane);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nq = (int)gridDim.x - 1;
        const int old = atomicAdd(my_flags + 3, 1);
        if (old == nq - 1) {
            hcu_store_system(my_flags + 3, 0);
            __threadfence_system();
            hcu_store_system(my_flags + 2, epoch);
        }
    }
}

extern "C" int hcu_quantize_route_fp8(
        const void* x, void* out, void* scale, int rows, int hidden,
        const void* ids, void* ids_all, void* ids_g,
        void* my_flags, void* counts, void* offsets,
        void* route_src, void* route_token, void* route_slot,
        void* route_owner, int rank, int e_local, int ranks, int topk,
        int epoch, void* peer_ids, void* peer_flags,
        const void* eplb_meta, int num_logical, hipStream_t stream) {
    if (ranks <= 0) return 0;
    if (e_local > 512) return 2;
    if (rows > 0 && (hidden & 7)) return 2;
    const int rows_per_block = HCU_THREADS / 64;
    const int qblocks =
        rows > 0 ? (rows + rows_per_block - 1) / rows_per_block : 0;
    const int blocks = 1 + qblocks;
    hcu_quantize_route_fp8_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)x, (uint8_t*)out, (float*)scale,
        rows, hidden, (const int64_t*)ids, (int16_t*)ids_all,
        (int16_t*)ids_g, (int*)my_flags, (int*)counts, (int*)offsets,
        (int*)route_src, (int*)route_token, (int*)route_slot,
        (int16_t*)route_owner, rank, e_local, ranks, topk,
        (int16_t* const*)peer_ids, (int* const*)peer_flags, epoch,
        (const int32_t*)eplb_meta, num_logical);
    return (int)hipGetLastError();
}

__global__ void hcu_dispatch_rows_fp8_kernel(const uint8_t* const* peers,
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
                                          int local_experts, int capacity,
                                          const int16_t* route_owner,
                                          const int32_t* eplb_meta,
                                          int num_logical, int rank) {
    const int total = tokens * hidden;
    const int vecs = total >> 3;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < vecs;
         v += gridDim.x * blockDim.x) {
        const int base = v << 3;
        const int t = base / hidden;
        const int h = base - t * hidden;
        float acc[8] = {};
        for (int k = 0; k < topk; ++k) {
            int owner;
            if (route_owner != nullptr) {
                // Precomputed once per route by the quantize+route kernel, so
                // the combine does one int16 load instead of an EPLB lookup
                // and a division per hidden vector.
                owner = route_owner[t * topk + k];
                if (owner < 0) continue;
            } else {
                const int expert = ids[t * topk + k];
                if (expert < 0) continue;
                if (eplb_meta != nullptr) {
                    // Fused EPLB: the token owner (this rank) is the source, so the
                    // same (token, slot, source) key picks the copy that served it.
                    if (expert >= num_logical) continue;
                    const int phy = hcu_eplb_phys(eplb_meta, num_logical, expert,
                                                  t * topk + k + rank);
                    owner = phy / local_experts;
                } else {
                    owner = expert / local_experts;
                }
                if (owner >= ranks) continue;
            }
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

extern "C" int hcu_dispatch_rows_fp8(void** peers, void** peer_scale,
                                 const void* route_src, const void* route_token,
                                 const void* offsets, int experts, void* out,
                                 void* scale, int max_routes, int hidden,
                                 void* peer_flags, int epoch,
                                 hipStream_t stream) {
    if (max_routes <= 0 || (hidden & 15)) return 0;
    const int blocks = max_routes < 256 ? max_routes : 256;
    hcu_dispatch_rows_fp8_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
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
                                  const void* route_owner,
                                  const void* eplb_meta, int num_logical, int rank,
                                  hipStream_t stream) {
    const int total = tokens * hidden;
    if (total <= 0) return 0;
    const int vecs = total >> 3;
    const int blocks = (vecs + HCU_THREADS - 1) / HCU_THREADS;
    hcu_combine_owners_kernel<<<blocks, HCU_THREADS, 0, stream>>>(
        (const __hip_bfloat16*)contrib, (const int16_t*)ids,
        (const float*)weights,
        (__hip_bfloat16*)out, tokens, topk, hidden, ranks, local_experts,
        capacity, (const int16_t*)route_owner, (const int32_t*)eplb_meta,
        num_logical, rank);
    return (int)hipGetLastError();
}