// N128 register-direct FP8 GEMM on the pair-adjacent N32 packing.
//
// A CTA covers four consecutive N32 blocks (8 N16 tiles, 128 output
// columns).  KPAR consecutive K32 slices use separate accumulators; the
// K-split warps publish four tiles per LDS phase and reduce once.
//
// The same group body instantiates four schedules:
//   single-M  (MTMAX=1, KPAR2)  L1 + L2
//   MT2       (MTMAX=2, KPAR2)  L1 + L2
//   MT3       (MTMAX=3, KPAR1)  L2
//   hybrid    (3-tile MT3 groups + trailing MT2 groups)  L1

// Bit pattern of a bf16, so two results can share one 32-bit store.
__device__ __forceinline__ unsigned hcu_bf16_bits(float v) {
    const __hip_bfloat16 bf = __float2bfloat16(v);
    return reinterpret_cast<const unsigned short&>(bf);
}

template <bool FUSE_L1, int WARPS, int KPAR, int MTMAX,
          bool MXFP4 = false, bool CODE4 = false>
__device__ __forceinline__ void hcu_n128_group(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        __hip_bfloat16* out, int K, int N, float clamp,
        int e, int g, int warp, int lane, int start, int end,
        int ktiles, int k_per, int k0, int64_t block_stride,
        int m0, int nm, float (*partial)[16 * 64],
        hcu_i32x4 res_a, hcu_i32x4 res_b, hcu_i32x4 res_c,
        const unsigned char* wlane = nullptr,
        const unsigned char* xlane = nullptr,
        const unsigned char* w_chan = nullptr) {
    constexpr int TPP = 4;
    constexpr int PART_COLS = TPP * 16;
    const int frag_row = lane & 0xf;
    const int frag_col = (lane >> 4) << 3;
#if !HCU_BUF_LOAD
    const int nt32 = N >> 5;
#endif
    const int row00 = start + (m0 << 4);
    // The channel scale is one E8M0 byte for MXFP4, fp32 for the general paths.
    auto wscale = [&](int64_t idx) -> float {
        if constexpr (MXFP4) return hcu_chan_scale(w_chan + idx);
        else return w_scale[idx];
    };
    DUFragment<accumulator, 16, 16, 32, float> acc[KPAR][MTMAX][8]{};
    // K64-pair bases and their per-iteration deltas.  The loop advances the
    // pair index by one, so neither weight nor exponent address needs a
    // multiply inside it.
    const unsigned char* wp0 = nullptr;
    const unsigned char* xp0 = nullptr;
    int64_t wstep = 0;
    int64_t xstep = 0;
    if constexpr (MXFP4 || CODE4) {
        wp0 = wlane + (int64_t)(k0 >> 1) * 1024;
        wstep = (int64_t)(ktiles >> 1) * 1024;
        if constexpr (MXFP4) {
            xp0 = xlane + (int64_t)(k0 >> 1) * (int64_t)(N >> 6) * 128;
            xstep = (int64_t)(N >> 6) * 128;
        }
    }
    // 4-bit paths only: row * K changes per M tile, not per K step.
    const __hip_fp8_e4m3* apm[MTMAX];
    if constexpr (MXFP4 || CODE4) {
#pragma unroll
        for (int m = 0; m < MTMAX; ++m) {
            int row = row00 + m * 16 + frag_row;
            if (row >= end) row = end - 1;
            apm[m] = x + (int64_t)row * K + frag_col + (int64_t)k0 * 32;
        }
    }

#if HCU_BUF_LOAD
    if constexpr (MXFP4) {
        // Software-pipelined MXFP4 K loop.
        //
        // Two changes over the shared loop below:
        //  * the next K iteration's weight, shift and activation loads are
        //    issued before the wait on the current ones, so HBM latency
        //    overlaps the fold and the MMAs instead of stalling every step;
        //  * the eight folds are interleaved with the MMAs they feed: each
        //    fold (~23 VALU) is followed by the two tiles of the previous
        //    fragment, so MMA issue gaps carry VALU work and only two fold
        //    results are live at a time instead of all eight.
        static_assert(KPAR == 2, "MXFP4 needs KPAR == 2");
        constexpr bool FULL_M = (MTMAX == 1);
        const int niter = k_per / KPAR;
        const int64_t ktpairs = ktiles >> 1;
        uint4 raw[2][4];
        uint2 ex[2][2];
        uint2 ab[2][KPAR][MTMAX];
        auto load_stage = [&](auto tag, int it) {
            constexpr int B = decltype(tag)::value;
            const int i = it * KPAR;
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                const int kt = k0 + i + j;
#pragma unroll
                for (int m = 0; m < MTMAX; ++m) {
                    if (FULL_M || m < nm) {
                        int row = row00 + m * 16 + frag_row;
                        if (row >= end) row = end - 1;
                        const uint32_t aoff = (uint32_t)(
                            (int64_t)row * K + kt * 32 + frag_col);
                        hcu_buf_load8(ab[B][j][m], res_a, aoff);
                    }
                }
            }
            const uint32_t ktp = (uint32_t)((k0 + i) >> 1);
            const uint32_t xoff =
                (uint32_t)(g * 2 * 128) + (uint32_t)(lane & 15) * 8 +
                ktp * (uint32_t)((N >> 6) * 128);
            hcu_buf_load8(ex[B][0], res_c, xoff);
            hcu_buf_load8(ex[B][1], res_c, xoff + 128);
            const uint32_t boff = (uint32_t)(g * 4 * ktpairs * 1024) +
                                  ktp * 1024 + (uint32_t)lane * 16;
            const uint32_t bstride = (uint32_t)(ktpairs * 1024);
#pragma unroll
            for (int s = 0; s < 4; ++s)
                hcu_buf_load16(raw[B][s], res_b, boff + s * bstride);
        };
        auto fold = [&](auto tag, int j, int s) -> uint4 {
            constexpr int B = decltype(tag)::value;
            const uint4 w4 = raw[B][s];
            const uint2 w2 = (j == 0) ? make_uint2(w4.x, w4.y)
                                      : make_uint2(w4.z, w4.w);
            const unsigned word =
                (j == 0) ? ex[B][s >> 1].x : ex[B][s >> 1].y;
            return hcu_fp4x16_to_fp8x16(w2, word >> (16 * (s & 1)));
        };
        auto mma_tiles = [&](auto tag, int j, int s, const uint4& bv) {
            constexpr int B = decltype(tag)::value;
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (FULL_M || m < nm) {
                    DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                               row_major> af;
                    *reinterpret_cast<uint2*>(af.x) = ab[B][j][m];
                    const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                         make_uint2(bv.z, bv.w)};
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        DUFragment<matrix_b, 16, 16, 32,
                                   typename hcu_b_fragment<true>::type,
                                   col_major> bfr;
                        *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                        const int tile = s * 2 + t;
                        const auto old = acc[j][m][tile];
                        du_mma_sync(acc[j][m][tile], af, bfr, old);
                    }
                }
            }
        };
        auto compute = [&](auto tag) {
            uint4 bprev = fold(tag, 0, 0);
            int pj = 0;
            int ps = 0;
#pragma unroll
            for (int k = 1; k < KPAR * 4; ++k) {
                const int j = k >> 2;
                const int s = k & 3;
                const uint4 bnext = fold(tag, j, s);
                mma_tiles(tag, pj, ps, bprev);
                bprev = bnext;
                pj = j;
                ps = s;
            }
            mma_tiles(tag, pj, ps, bprev);
        };
        auto step_pf = [&](int it, auto cur_tag, auto nxt_tag) {
            constexpr int CUR = decltype(cur_tag)::value;
            // Drain the current stage first, then issue the next stage so its
            // loads overlap the whole current fold/MMA step.  A full vmcnt(0)
            // is used because partial counts assume in-order completion.
            hcu_buf_wait_all();
            load_stage(nxt_tag, it + 1);
            compute(cur_tag);
        };
        load_stage(hcu_buf_idx<0>{}, 0);
        int it = 0;
        for (; it + 2 < niter; it += 2) {
            step_pf(it, hcu_buf_idx<0>{}, hcu_buf_idx<1>{});
            step_pf(it + 1, hcu_buf_idx<1>{}, hcu_buf_idx<0>{});
        }
        // Tail: the remaining one or two iterations do not prefetch, so their
        // loads drain with a full vmcnt(0).
        if (it + 1 < niter) {
            hcu_buf_wait_all();
            load_stage(hcu_buf_idx<1>{}, it + 1);
            compute(hcu_buf_idx<0>{});
            hcu_buf_wait_all();
            compute(hcu_buf_idx<1>{});
        } else if (it < niter) {
            hcu_buf_wait_all();
            compute(hcu_buf_idx<0>{});
        }
    } else
#endif
    {
    for (int i = 0; i < k_per; i += KPAR) {
        uint4 b[KPAR][4];
        uint2 a[KPAR][MTMAX];
#if HCU_BUF_LOAD
#pragma unroll
        for (int j = 0; j < KPAR; ++j) {
            const int kt = k0 + i + j;
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (m < nm) {
                    int row = row00 + m * 16 + frag_row;
                    if (row >= end) row = end - 1;
                    const uint32_t aoff =
                        (uint32_t)((int64_t)row * K + kt * 32 + frag_col);
                    hcu_buf_load8(a[j][m], res_a, aoff);
                }
            }
        }
        if constexpr (MXFP4 || CODE4) {
            // One 16-byte load per (N32 block, K64 pair) plus the pair's 8-byte
            // exponent word from its own resource.
            const uint32_t ktp = (uint32_t)((k0 + i) >> 1);
            const int64_t ktpairs = ktiles >> 1;
            const uint32_t boff = (uint32_t)(g * 4 * ktpairs * 1024) +
                                  ktp * 1024 + (uint32_t)lane * 16;
            const uint32_t bstride = (uint32_t)(ktpairs * 1024);
            uint4 raw[4];
            uint2 ex[2];
            // Shift words first: they gate the table build, and the split waits
            // below then guarantee them at every level.
            if constexpr (MXFP4) {
                const uint32_t xoff =
                    (uint32_t)(g * 2 * 128) + (uint32_t)(lane & 15) * 8 +
                    ktp * (uint32_t)((N >> 6) * 128);
                hcu_buf_load8(ex[0], res_c, xoff);
                hcu_buf_load8(ex[1], res_c, xoff + 128);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s)
                hcu_buf_load16(raw[s], res_b, boff + s * bstride);
            // The per-block drain starts block 0's fold one memory latency
            // earlier.  It pays for code4, whose fold is only permutes
            // (-0.5..2.9%), but costs 0.9..1.5% on MXFP4, where the table build
            // is long enough that the earlier start does not matter and the
            // extra waits do - so MXFP4 keeps one drain.
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if constexpr (CODE4) {
                    if (s == 0) {
                        HCU_BUF_WAITN(3, raw[0].x);
                    } else if (s == 1) {
                        HCU_BUF_WAITN(2, raw[0].x);
                    } else if (s == 2) {
                        HCU_BUF_WAITN(1, raw[0].x);
                    } else {
                        HCU_BUF_WAITN(0, raw[0].x);
                    }
                } else if (s == 0) {
                    hcu_buf_wait0(raw[0].x);
                }
#pragma unroll
                for (int j = 0; j < KPAR; ++j) {
                    const uint4 w4 = raw[s];
                    const uint2 w2 = (j == 0) ? make_uint2(w4.x, w4.y)
                                              : make_uint2(w4.z, w4.w);
                    if constexpr (CODE4) {
                        b[j][s] = hcu_code4x16_to_fp8x16(w2);
                    } else {
                        const unsigned word =
                            (j == 0) ? ex[s >> 1].x : ex[s >> 1].y;
                        b[j][s] = hcu_fp4x16_to_fp8x16(
                            w2, word >> (16 * (s & 1)));
                    }
                }
            }
        } else {
            const uint32_t blk =
                (uint32_t)(g * 4 * ktiles * 1024) + (uint32_t)lane * 16;
            const uint32_t bstride = (uint32_t)block_stride;
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                const int kt = k0 + i + j;
                const uint32_t boff = blk + (uint32_t)(kt * 1024);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    hcu_buf_load16(b[j][s], res_b, boff + s * bstride);
                }
            }
            hcu_buf_wait0(b[0][0].x);
        }
#else
        if constexpr (MXFP4 || CODE4) {
            // KPAR is 2, so one 16-byte lane load per N32 block covers both K32
            // blocks of the iteration: four requests instead of eight.
            static_assert(KPAR == 2, "4-bit weights need KPAR == 2");
            const unsigned char* wp = wp0;
            const unsigned char* xp = xp0;   // MXFP4 only, unused otherwise
            uint4 wv[4];
            uint2 ex[2];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                wv[s] = *reinterpret_cast<const uint4*>(
                    wp + (int64_t)s * wstep);
            if constexpr (MXFP4) {
#pragma unroll
                for (int u = 0; u < 2; ++u)
                    ex[u] = *reinterpret_cast<const uint2*>(xp + u * 128);
            }
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint4 w4 = wv[s];
                    const uint2 w2 = (j == 0) ? make_uint2(w4.x, w4.y)
                                             : make_uint2(w4.z, w4.w);
                    if constexpr (CODE4) {
                        b[j][s] = hcu_code4x16_to_fp8x16(w2);
                    } else {
                        const unsigned word =
                            (j == 0) ? ex[s >> 1].x : ex[s >> 1].y;
                        b[j][s] = hcu_fp4x16_to_fp8x16(
                            w2, word >> (16 * (s & 1)));
                    }
                }
#pragma unroll
                for (int m = 0; m < MTMAX; ++m) {
                    if (m < nm)
                        a[j][m] = *reinterpret_cast<const uint2*>(
                            apm[m] + j * 32);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < KPAR; ++j) {
                const int kt = k0 + i + j;
                const int64_t base =
                    ((((int64_t)e * nt32 + g * 4) * ktiles + kt) * 64 + lane) *
                    16;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    b[j][s] = *reinterpret_cast<const uint4*>(
                        w + base + s * block_stride);
                }
#pragma unroll
                for (int m = 0; m < MTMAX; ++m) {
                    if (m < nm) {
                        int row = row00 + m * 16 + frag_row;
                        if (row >= end) row = end - 1;
                        a[j][m] = *reinterpret_cast<const uint2*>(
                            x + (int64_t)row * K + kt * 32 + frag_col);
                    }
                }
            }
        }
#endif
#pragma unroll
        for (int j = 0; j < KPAR; ++j) {
#pragma unroll
            for (int m = 0; m < MTMAX; ++m) {
                if (m < nm) {
                    DUFragment<matrix_a, 16, 16, 32, __hip_fp8_e4m3,
                               row_major> af;
                    *reinterpret_cast<uint2*>(af.x) = a[j][m];
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint4 bv = b[j][s];
                        const uint2 bf[2] = {make_uint2(bv.x, bv.y),
                                             make_uint2(bv.z, bv.w)};
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            DUFragment<matrix_b, 16, 16, 32,
                                       typename hcu_b_fragment<
                                           MXFP4 || CODE4>::type,
                                       col_major> bfr;
                            *reinterpret_cast<uint2*>(bfr.x) = bf[t];
                            const int tile = s * 2 + t;
                            const auto old = acc[j][m][tile];
                            du_mma_sync(acc[j][m][tile], af, bfr, old);
                        }
                    }
                }
            }
        }
        if constexpr (MXFP4 || CODE4) {
            wp0 += 1024;
            if constexpr (MXFP4) xp0 += xstep;
        }
#pragma unroll
        for (int m = 0; m < MTMAX; ++m) apm[m] += KPAR * 32;
    }
    }

#pragma unroll
    for (int j = 1; j < KPAR; ++j) {
#pragma unroll
        for (int m = 0; m < MTMAX; ++m) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    acc[0][m][t].x[q] += acc[j][m][t].x[q];
            }
        }
    }

    for (int m = 0; m < MTMAX; ++m) {
        if (m < nm) {
            const int row0 = row00 + m * 16;
            for (int ph = 0; ph < 2; ++ph) {
#pragma unroll
                for (int u = 0; u < TPP; ++u) {
                    const int t = ph * TPP + u;
                    du_store_matrix_sync(partial[warp] + u * 16,
                                         acc[0][m][t], PART_COLS,
                                         mem_row_major);
                }
                hcu_workgroup_barrier();

                if constexpr (FUSE_L1) {
                    const int mid_cols = N >> 1;
                    constexpr int kCols = TPP * 8;
                    // The K32 path folds two adjacent columns into one 32-bit
                    // store (one address and one store instead of two of
                    // each); the other formats keep one column per store,
                    // where the pair's temporaries cost more than it saves.
                    constexpr int kWidth = MXFP4 ? 2 : 1;
                    constexpr int kUnits = kCols / kWidth;
                    for (int idx = warp * 64 + lane; idx < 16 * kUnits;
                         idx += 64 * WARPS) {
                        const int r = idx / kUnits;
                        const int o = (idx - r * kUnits) * kWidth;
                        const int u = o >> 3;
                        const int cc = o & 7;
                        const int t = ph * TPP + u;
                        const int row = row0 + r;
                        if (row < end) {
                            const float xs = x_scale[row];
                            const int64_t sbase =
                                (int64_t)e * N + g * 128 + t * 16;
                            unsigned packed = 0;
#pragma unroll
                            for (int q = 0; q < kWidth; ++q) {
                                float gate = 0.0f;
                                float up = 0.0f;
#pragma unroll
                                for (int w2 = 0; w2 < WARPS; ++w2) {
                                    gate += partial[w2][r * PART_COLS +
                                                        u * 16 + cc + q];
                                    up += partial[w2][r * PART_COLS +
                                                      u * 16 + 8 + cc + q];
                                }
                                gate *= xs * wscale(sbase + cc + q);
                                up *= xs * wscale(sbase + 8 + cc + q);
                                gate = fminf(gate, clamp);
                                up = fmaxf(-clamp, fminf(clamp, up));
                                packed |= hcu_bf16_bits(
                                              (gate / (1.0f + expf(-gate))) * up)
                                          << (16 * q);
                            }
                            unsigned char* dst =
                                reinterpret_cast<unsigned char*>(
                                    out + (int64_t)row * mid_cols + g * 64 +
                                    t * 8 + cc);
                            if constexpr (kWidth == 2)
                                *reinterpret_cast<unsigned*>(dst) = packed;
                            else
                                *reinterpret_cast<unsigned short*>(dst) =
                                    (unsigned short)packed;
                        }
                    }
                } else {
                    constexpr int kCols = TPP * 16;
                    constexpr int kWidth = MXFP4 ? 2 : 1;
                    constexpr int kUnits = kCols / kWidth;
                    for (int idx = warp * 64 + lane; idx < 16 * kUnits;
                         idx += 64 * WARPS) {
                        const int r = idx / kUnits;
                        const int c = (idx - r * kUnits) * kWidth;
                        const int u = c >> 4;
                        const int cc = c & 15;
                        const int row = row0 + r;
                        if (row < end) {
                            const float xs = x_scale[row];
                            const int col =
                                g * 128 + (ph * TPP + u) * 16 + cc;
                            unsigned packed = 0;
#pragma unroll
                            for (int q = 0; q < kWidth; ++q) {
                                float value = 0.0f;
#pragma unroll
                                for (int w2 = 0; w2 < WARPS; ++w2)
                                    value += partial[w2][r * PART_COLS +
                                                         u * 16 + cc + q];
                                value *= xs *
                                         wscale((int64_t)e * N + col + q);
                                packed |= hcu_bf16_bits(value) << (16 * q);
                            }
                            unsigned char* dst = reinterpret_cast<unsigned char*>(
                                out + (int64_t)row * N + col);
                            if constexpr (kWidth == 2)
                                *reinterpret_cast<unsigned*>(dst) = packed;
                            else
                                *reinterpret_cast<unsigned short*>(dst) =
                                    (unsigned short)packed;
                        }
                    }
                }
                hcu_workgroup_barrier();
            }
        }
    }
}

template <bool FUSE_L1, int WARPS, int KPAR, int MTMAX, bool HYBRID,
          bool MXFP4 = false, bool CODE4 = false>
__global__ __launch_bounds__(64 * WARPS)
void hcu_fp8_gemm_n128_kernel(
        const __hip_fp8_e4m3* x, const float* x_scale,
        const __hip_fp8_e4m3* w, const float* w_scale,
        const int32_t* offsets, __hip_bfloat16* out,
        int K, int N, float clamp,
        const unsigned char* w_expo, const unsigned char* w_chan = nullptr) {
    const int e = blockIdx.y;
    const int g = blockIdx.x;
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const int mtiles = (end - start + 15) >> 4;
    const int ktiles = K >> 5;
    const int k_per = ktiles / WARPS;
    const int k0 = warp * k_per;
    const int64_t block_stride = (int64_t)ktiles * 1024;
    // MXFP4: per-lane stream bases; only the K64 index changes per iteration.
    const unsigned char* wlane = nullptr;
    const unsigned char* xlane = nullptr;
    if constexpr (MXFP4 || CODE4) {
        wlane = reinterpret_cast<const unsigned char*>(w) +
                ((int64_t)e * (N >> 5) + g * 4) * (ktiles >> 1) * 1024 +
                (int64_t)lane * 16;
    }
    if constexpr (MXFP4) {
        xlane = w_expo + ((int64_t)e * (ktiles >> 1) * (N >> 6) + g * 2) * 128 +
                (int64_t)(lane & 15) * 8;
    }
    const hcu_i32x4 res_a = hcu_make_buffer(x);
    // 4-bit experts store N*K/2 bytes, one byte per weight otherwise.
    const hcu_i32x4 res_b = hcu_make_buffer(
        w + (int64_t)e * ((MXFP4 || CODE4) ? (int64_t)N * K / 2
                                           : (int64_t)N * K));
    // The 4-bit shifts come from a second tensor; give them their own resource
    // so both streams use MUBUF offsets.
    const hcu_i32x4 res_c =
        hcu_make_buffer(MXFP4 ? (const void*)(w_expo +
            (int64_t)e * (ktiles >> 1) * (N >> 6) * 128)
                              : nullptr);
    __shared__ float partial[WARPS][16 * 64];

    for (int m0 = 0; m0 < mtiles; ) {
        const int remaining = mtiles - m0;
        if constexpr (HYBRID) {
            if (remaining >= 3) {
                hcu_n128_group<FUSE_L1, WARPS, 1, 3, MXFP4, CODE4>(
                    x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp,
                    lane, start, end, ktiles, k_per, k0, block_stride, m0, 3,
                    partial, res_a, res_b, res_c, wlane, xlane, w_chan);
                m0 += 3;
            } else {
                hcu_n128_group<FUSE_L1, WARPS, 2, 2, MXFP4, CODE4>(
                    x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp,
                    lane, start, end, ktiles, k_per, k0, block_stride, m0,
                    remaining, partial, res_a, res_b, res_c, wlane, xlane,
                    w_chan);
                m0 += remaining;
            }
        } else {
            const int nm = (remaining < MTMAX) ? remaining : MTMAX;
            hcu_n128_group<FUSE_L1, WARPS, KPAR, MTMAX, MXFP4, CODE4>(
                x, x_scale, w, w_scale, out, K, N, clamp, e, g, warp, lane,
                start, end, ktiles, k_per, k0, block_stride, m0, nm,
                partial, res_a, res_b, res_c, wlane, xlane, w_chan);
            m0 += nm;
        }
    }
}

template <bool FUSE_L1, int WARPS, int KPAR, int MTMAX, bool HYBRID,
          bool MXFP4 = false, bool CODE4 = false>
static int hcu_fp8_gemm_n128_launch(
        const void* x, const void* x_scale, const void* w, const void* w_scale,
        const void* offsets, void* out, int experts, int k, int n, float clamp,
        hipStream_t stream, const void* w_expo = nullptr) {
    if (experts <= 0 || n <= 0 || (k & 31) || (n & 127)) return 2;
    constexpr int kNeed = HYBRID ? WARPS * 2 : WARPS * KPAR;
    if (((k >> 5) % kNeed) != 0) return 2;
    if constexpr (MXFP4 || CODE4) {
        // The paired K32 packing needs an even number of blocks per expert.
        if ((k & 63) || (k >> 5) < WARPS * KPAR) return 2;
    }
#if HCU_BUF_LOAD
    if constexpr (MXFP4 || CODE4) {
        // 32-bit offen offsets: one expert's stream must fit 4 GiB.
        if ((int64_t)k * n / 2 >= (int64_t)1 << 32) return 2;
    }
#endif
    // MXFP4 ships the per-channel scale as E8M0 bytes behind the same pointer.
    const unsigned char* w_chan = nullptr;
    if constexpr (MXFP4) w_chan = (const unsigned char*)w_scale;
    const dim3 grid(n / 128, experts);
    hcu_fp8_gemm_n128_kernel<FUSE_L1, WARPS, KPAR, MTMAX, HYBRID, MXFP4,
                             CODE4>
        <<<grid, 64 * WARPS, 0, stream>>>(
            (const __hip_fp8_e4m3*)x, (const float*)x_scale,
            (const __hip_fp8_e4m3*)w, (const float*)w_scale,
            (const int32_t*)offsets, (__hip_bfloat16*)out, k, n, clamp,
            (const unsigned char*)w_expo, w_chan);
    return (int)hipGetLastError();
}

extern "C" int hcu_gemm_l1_n128(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 1, false>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 1, false>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l1_n128_mt2(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 2, false>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128_mt2(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 2, false>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l2_n128_mt3(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 1, 3, false>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l1_n128_hybrid(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 2, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

// MXFP4 entries: the weight pointer is a nibble stream (16 bytes per lane per
// N32 block, two K32 halves) and ``wx`` carries the block shifts.  Only the
// KPAR=2 schedules are provided; MT3/MT3i run a single K32 block per step and
// would need a different grain.
extern "C" int hcu_gemm_l1_n128_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 1, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream, wx);
}

extern "C" int hcu_gemm_l2_n128_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 1, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream, wx);
}

extern "C" int hcu_gemm_l1_n128_mt2_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        float clamp, hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 2, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream, wx);
}

extern "C" int hcu_gemm_l2_n128_mt2_mxfp4(
        const void* x, const void* xs, const void* w, const void* wx,
        const void* ws, const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 2, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream, wx);
}

// Per-channel 4-bit entries (FP8 signatures: one nibble stream + one scale per
// output channel).
extern "C" int hcu_gemm_l1_n128_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 1, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 1, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}

extern "C" int hcu_gemm_l1_n128_mt2_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n, float clamp,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<true, 4, 2, 2, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, clamp, stream);
}

extern "C" int hcu_gemm_l2_n128_mt2_code4(
        const void* x, const void* xs, const void* w, const void* ws,
        const void* off, void* out, int e, int k, int n,
        hipStream_t stream) {
    return hcu_fp8_gemm_n128_launch<false, 4, 2, 2, false, false, true>(
        x, xs, w, ws, off, out, e, k, n, 0.0f, stream);
}
