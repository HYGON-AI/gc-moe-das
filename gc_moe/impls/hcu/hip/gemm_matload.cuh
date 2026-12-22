// N128 MXFP4 GEMM with global->LDS matrix loads and register-direct MMA.
//
// A CTA covers four adjacent N32 blocks (128 output columns); warp w owns
// block 4*g+w and walks the whole K dimension for its band.  Activation rows
// are staged into LDS with matrix_load_128x16_b8 (16 rows x 128 bytes per K128
// stage) and read back as MMA fragments with ds_read_matrix_trans_format.
// Weights go through buffer_load and the MXFP4->E5M2 fold in registers, as in
// gemm_n128.cuh.  Two LDS stages double-buffer A across K128 steps.
//
// gfx938 reads a stale m0 if s_mov_b32 m0 is followed immediately by
// ds_read_matrix_trans_format, so the fragment read pads with s_nop 4.

typedef int8_t hcu_ml_i8x8 __attribute__((ext_vector_type(8)));
typedef int32_t hcu_ml_i32x4 __attribute__((ext_vector_type(4)));
typedef float hcu_ml_f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t hcu_ml_u32x4 __attribute__((ext_vector_type(4)));

union hcu_ml_frag16 {
    hcu_ml_i8x8 halves[2];
    hcu_ml_i32x4 words;
};

__device__ __forceinline__ void hcu_ml_block_barrier() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void hcu_ml_wait_lds() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void hcu_ml_wait_global() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

template <int RH>
__device__ __forceinline__ void hcu_ml_read_a_half(
        uint32_t base_addr, hcu_ml_i32x4 (&f)[RH]) {
    const uint32_t address = base_addr | 0x80000000u;
    if constexpr (RH == 1) {
        asm volatile(
            "s_mov_b32 m0, %1\n\t"
            "s_nop 4\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            : "=&v"(f[0]) : "s"(address) : "memory", "m0");
    } else if constexpr (RH == 2) {
        asm volatile(
            "s_mov_b32 m0, %2\n\t"
            "s_nop 4\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            : "=&v"(f[0]), "=&v"(f[1]) : "s"(address) : "memory", "m0");
    } else if constexpr (RH == 3) {
        asm volatile(
            "s_mov_b32 m0, %3\n\t"
            "s_nop 4\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            : "=&v"(f[0]), "=&v"(f[1]), "=&v"(f[2]) : "s"(address) : "memory", "m0");
    } else if constexpr (RH == 4) {
        asm volatile(
            "s_mov_b32 m0, %4\n\t"
            "s_nop 4\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            : "=&v"(f[0]), "=&v"(f[1]), "=&v"(f[2]), "=&v"(f[3])
            : "s"(address) : "memory", "m0");
    } else if constexpr (RH == 8) {
        asm volatile(
            "s_mov_b32 m0, %8\n\t"
            "s_nop 4\n\t"
            "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %1, m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %2, m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %3, m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %4, m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %5, m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %6, m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            "ds_read_matrix_trans_format %7, m0 offset:14336 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
            : "=&v"(f[0]), "=&v"(f[1]), "=&v"(f[2]), "=&v"(f[3]),
              "=&v"(f[4]), "=&v"(f[5]), "=&v"(f[6]), "=&v"(f[7])
            : "s"(address) : "memory", "m0");
    }
}

template <bool FUSE_L1, int WARPS, int ROWS, bool FULL_M>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_matload_mxfp4_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp,
        const unsigned char* w_expo, const unsigned char* w_chan) {
    constexpr int RH = ROWS / 16;
    constexpr int LDS_STAGE = ROWS * 128;
    constexpr int SUBS_PER_WARP = (RH + WARPS - 1) / WARPS;
    __shared__ __align__(4096) unsigned char smem[2 * LDS_STAGE];

    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int e = blockIdx.y;
    const int g = blockIdx.x;
    const int nb = g * WARPS + warp;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;
    const int K64 = K >> 6;
    const int nst = K >> 7;
    const int n64s = N >> 6;
    const int shift = (nb & 1) * 16;
    const uint32_t lds = __builtin_amdgcn_readfirstlane((uint32_t)(uintptr_t)smem);
    const hcu_i32x4 res_b =
        hcu_make_buffer(w + (int64_t)e * ((int64_t)N * K / 2));
    const hcu_i32x4 res_c =
        hcu_make_buffer(w_expo + (int64_t)e * K64 * n64s * 128);
    const uint32_t wbase =
        (uint32_t)((int64_t)nb * K64 * 1024) + (uint32_t)lane * 16;
    const uint32_t xbase =
        (uint32_t)(nb >> 1) * 128 + (uint32_t)(lane & 15) * 8;
    auto wscale = [&](int64_t idx) -> float {
        return hcu_chan_scale(w_chan + idx);
    };

    for (int m0 = 0; m0 < mtiles;) {
        const int remaining = mtiles - m0;
        const int nm = (FULL_M || remaining >= RH) ? RH : remaining;
        const int row00 = start + (m0 << 4);
        hcu_ml_f32x4 acc[RH][2] = {};
        uint4 raw[2][2];
        uint2 ex[2][2];

        auto load_stage = [&](auto tag, int st) {
            constexpr int B = decltype(tag)::value;
            const int ktp = st * 2;
            hcu_buf_load16(raw[B][0], res_b, wbase + (uint32_t)(ktp * 1024));
            hcu_buf_load16(raw[B][1], res_b,
                           wbase + (uint32_t)((ktp + 1) * 1024));
            hcu_buf_load8(ex[B][0], res_c,
                          xbase + (uint32_t)(ktp * n64s) * 128);
            hcu_buf_load8(ex[B][1], res_c,
                          xbase + (uint32_t)((ktp + 1) * n64s) * 128);
            const uint32_t kbyte = (uint32_t)(st * 128);
#pragma unroll
            for (int i = 0; i < SUBS_PER_WARP; ++i) {
                const int sub = warp + i * WARPS;
                if (sub < RH) {
                    const int row_sub = row00 + sub * 16;
                    if (row_sub < end) {
                        int valid = end - row_sub;
                        if (valid > 16) valid = 16;
                        const uint64_t addr =
                            (uint64_t)(x + (int64_t)row_sub * K + kbyte);
                        hcu_ml_u32x4 desc;
                        desc[0] = __builtin_amdgcn_readfirstlane(
                            (uint32_t)addr);
                        desc[1] = __builtin_amdgcn_readfirstlane(
                            (uint32_t)(addr >> 32));
                        desc[2] =
                            __builtin_amdgcn_readfirstlane((uint32_t)K);
                        desc[3] = __builtin_amdgcn_readfirstlane(
                            (1u << 16) | ((uint32_t)(16 - valid) << 8));
                        const uint32_t dst = __builtin_amdgcn_readfirstlane(
                            (lds + B * LDS_STAGE + sub * 2048) | 0x80000000u);
                        asm volatile(
                            "s_nop 4\n\t"
                            "matrix_load_128x16_b8 %0, %1, moffset:0 t lds\n\t"
                            :: "s"(desc), "s"(dst) : "memory");
                    }
                }
            }
        };

        auto mma_k64 = [&](const hcu_ml_i32x4 (&ah)[RH],
                           const hcu_ml_frag16& b0,
                           const hcu_ml_frag16& b1) {
#pragma unroll
            for (int rh = 0; rh < RH; ++rh) {
                hcu_ml_frag16 af;
                af.words = ah[rh];
                acc[rh][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                    af.halves[0], b0.halves[0], acc[rh][0], false, false);
                acc[rh][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                    af.halves[0], b0.halves[1], acc[rh][1], false, false);
                acc[rh][0] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                    af.halves[1], b1.halves[0], acc[rh][0], false, false);
                acc[rh][1] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                    af.halves[1], b1.halves[1], acc[rh][1], false, false);
            }
        };

        auto compute_stage = [&](auto tag, auto next_tag, int st) {
            constexpr int B = decltype(tag)::value;
            hcu_ml_i32x4 ah[RH];
            hcu_ml_read_a_half<RH>(lds + B * LDS_STAGE, ah);
            if (st + 1 < nst) load_stage(next_tag, st + 1);
            hcu_ml_wait_lds();
            hcu_ml_frag16 b0, b1;
            {
                const uint4 w4 = raw[B][0];
                const uint2 exw = ex[B][0];
                const uint4 f0 = hcu_fp4x16_to_fp8x16(
                    make_uint2(w4.x, w4.y), exw.x >> shift);
                const uint4 f1 = hcu_fp4x16_to_fp8x16(
                    make_uint2(w4.z, w4.w), exw.y >> shift);
                b0.words = __builtin_bit_cast(hcu_ml_i32x4, f0);
                b1.words = __builtin_bit_cast(hcu_ml_i32x4, f1);
            }
            mma_k64(ah, b0, b1);
            hcu_ml_read_a_half<RH>(lds + B * LDS_STAGE + 1024, ah);
            {
                const uint4 w4 = raw[B][1];
                const uint2 exw = ex[B][1];
                const uint4 f0 = hcu_fp4x16_to_fp8x16(
                    make_uint2(w4.x, w4.y), exw.x >> shift);
                const uint4 f1 = hcu_fp4x16_to_fp8x16(
                    make_uint2(w4.z, w4.w), exw.y >> shift);
                b0.words = __builtin_bit_cast(hcu_ml_i32x4, f0);
                b1.words = __builtin_bit_cast(hcu_ml_i32x4, f1);
            }
            hcu_ml_wait_lds();
            mma_k64(ah, b0, b1);
            if (st + 1 < nst) hcu_ml_wait_global();
            hcu_ml_block_barrier();
        };

        load_stage(hcu_buf_idx<0>{}, 0);
        hcu_ml_wait_global();
        hcu_ml_wait_lds();
        hcu_ml_block_barrier();
        for (int st = 0; st < nst; st += 2) {
            compute_stage(hcu_buf_idx<0>{}, hcu_buf_idx<1>{}, st);
            if (st + 1 < nst)
                compute_stage(hcu_buf_idx<1>{}, hcu_buf_idx<0>{}, st + 1);
        }

        const int row_in_tile = lane & 15;
        const int col_lane = lane >> 4;
#pragma unroll
        for (int rh = 0; rh < RH; ++rh) {
            const int row = row00 + rh * 16 + row_in_tile;
            if (row < end) {
                const float xs = x_scale[row];
                if constexpr (FUSE_L1) {
                    const int mid = N >> 1;
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int tile_base = nb * 32 + t * 16;
                        const int64_t wb = (int64_t)e * N + tile_base;
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const int cc = col_lane + 4 * q;
                            float gate = acc[rh][t][q] * xs * wscale(wb + cc);
                            float up = acc[rh][t][q + 2] * xs *
                                       wscale(wb + 8 + cc);
                            gate = fminf(gate, clamp);
                            up = fmaxf(-clamp, fminf(clamp, up));
                            const float v = (gate / (1.0f + expf(-gate))) * up;
                            const int col = (nb * 2 + t) * 8 + cc;
                            out[(int64_t)row * mid + col] = __float2bfloat16(v);
                        }
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int tile_base = nb * 32 + t * 16;
                        const int64_t wb = (int64_t)e * N + tile_base;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int cc = col_lane + 4 * q;
                            const float v = acc[rh][t][q] * xs * wscale(wb + cc);
                            out[(int64_t)row * N + tile_base + cc] =
                                __float2bfloat16(v);
                        }
                    }
                }
            }
        }
        m0 += nm;
    }
}

template <bool FUSE_L1, int WARPS, int ROWS, bool FULL_M>
static int hcu_fp8_gemm_matload_mxfp4_launch(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    if (e <= 0 || n <= 0 || k <= 0 || (k & 127) || (n % (32 * WARPS))) return 0;
    dim3 grid(n / (32 * WARPS), e);
    hcu_fp8_gemm_matload_mxfp4_kernel<FUSE_L1, WARPS, ROWS, FULL_M>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)xs,
            (const __hip_fp8_e4m3*)w, (const float*)ws,
            (const int32_t*)off, (__hip_bfloat16*)out, k, n, clamp,
            (const unsigned char*)wx, (const unsigned char*)ws);
    return (int)hipGetLastError();
}

extern "C" int hcu_gemm_l1_n128_matload_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    return hcu_fp8_gemm_matload_mxfp4_launch<true, 4, 64, true>(
        x, xs, w, wx, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128_matload_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_matload_mxfp4_launch<false, 4, 64, true>(
        x, xs, w, wx, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l1_n128_matload128_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    return hcu_fp8_gemm_matload_mxfp4_launch<true, 4, 128, true>(
        x, xs, w, wx, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128_matload128_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_matload_mxfp4_launch<false, 4, 128, true>(
        x, xs, w, wx, ws, off, out, e, k, n, 0.0f, stream);
}
