#pragma once

// MXFP4 (E2M1 codes + one UE8M0 scale per 32 K elements) and per-channel 4-bit
// codes, both to E5M2 bytes for the mixed `fp8_bf8` MMA.
//
// E2M1 has a single mantissa bit, so every one of its eight magnitudes is
// representable in E5M2 without rounding; the byte table is
//
//   code  0     1     2     3     4     5     6     7
//         0.0   0.5   1.0   1.5   2.0   3.0   4.0   6.0
//   0x00  0x38  0x3C  0x3E  0x40  0x42  0x44  0x46
//
// and the sign is bit 3 of the code, so negative codes use the same eight
// magnitudes plus 0x80 (code 8 -> 0x80 = -0, code 15 -> 0xC6 = -6).
//
// NIBBLE LAYOUT (packer and kernel must agree): per (N32 block, K64 block) a
// lane owns 16 bytes holding two consecutive K32 blocks,
//
//   bytes 0..7   K32 half 0: N16 tile 0 (0..3), N16 tile 1 (4..7)
//   bytes 8..15  K32 half 1: N16 tile 0 (8..11), N16 tile 1 (12..15)
//
// and within each 4-byte group elements 0..3 sit in the low nibbles and 4..7 in
// the high nibbles, so a 32-bit word splits into two ordered quads and the two
// sign bits of a byte are at bit 3 (low element) and bit 7 (high element).
//
// Two scale schemes are supported:
//
//   MXFP4      the source block scale stays per 32 K elements and is folded
//              into the lookup table per fragment (a power-of-two multiply
//              only shifts the E4M3 exponent, so the fold is a byte-wise add).
//   per-channel one scale per output channel, applied by the epilogue, so the
//              table is a constant and the kernel streams no exponents at all.

// The 4-bit paths emit **E5M2** bytes, and the weight operand of the MMA is
// bf8 (the mixed `fp8_bf8` variant, activations stay E4M3).  E5M2 has a 5-bit
// exponent, so the block shift is folded with `(shift << 2)` and may span 13
// doublings (8192x) instead of E4M3's 6 (64x); the E2M1 magnitudes need one
// mantissa bit and E5M2 has two, so every code point is still exact and the
// result is bit-identical to the E4M3 form.
//
//   magnitude  0     0.5   1.0   1.5   2.0   3.0   4.0   6.0
//   E5M2 byte  0x00  0x38  0x3C  0x3E  0x40  0x42  0x44  0x46
//
// (1.5 is (15<<2)|2 = 0x3E: E5M2 keeps its mantissa LSB at bit 1, not bit 2.)
#define HCU_FP4_LUT_LO 0x3E3C3800u   // magnitudes 0..3
#define HCU_FP4_LUT_HI 0x46444240u   // magnitudes 4..7

// Which B fragment type the 4-bit paths need: bf8 for the mixed MMA, e4m3 for
// the FP8 path.
template <bool W4> struct hcu_b_fragment {
    using type = __hip_fp8_e4m3;
};
template <> struct hcu_b_fragment<true> {
    using type = __hip_fp8_e5m2;
};

// MXFP4's per-channel scale is exactly 2^p, shipped as one E8M0 byte: the
// float is that byte shifted into the exponent field, so the value costs one
// shift and the epilogue touches one byte per output column instead of four.
__device__ __forceinline__ float hcu_chan_scale(const unsigned char* p) {
    return __uint_as_float((unsigned)*p << 23);
}

// ---------------------------------------------------------------- MXFP4
// The two table halves for one 8-element fragment.  ``expo`` holds the
// pre-scaled block shifts of this fragment's two N16 tiles in bytes 0 and 1, so
// ``IDX`` picks one and a single v_perm broadcasts it into every byte.  A
// constant selector keeps that one instruction, and the table's magnitude-0
// entry stays 0x00 because only bytes 1..3 of it are offset.
template <int IDX>
__device__ __forceinline__ uint2 hcu_fp4x8_table(unsigned expo) {
    const unsigned bcast =
        __builtin_amdgcn_perm(expo, expo, 0x01010101u * (unsigned)IDX);
    return make_uint2(HCU_FP4_LUT_LO + (bcast & 0xFFFFFF00u),
                      HCU_FP4_LUT_HI + bcast);
}

// Sixteen nibbles (one uint2 = the two 8-byte B fragments of one K32 half per
// N32 block) -> one uint4 of E5M2 bytes, block scale folded in.
//
// v_perm_b32 indexes with the low FOUR bits of each selector byte (8..15 read
// as zero, above that 0xFF), so the selectors are masked down to the three
// magnitude bits; the sign bits cannot come out of the permute - an 8-byte table
// cannot hold the sixteen signed codes - and are inserted afterwards: one 64-bit
// shift (a single instruction here, unlike 64-bit AND/OR which split into two
// 32-bit ops) brings both low-nibble signs to bit 7, then four fused
// v_and_or_b32.
__device__ __forceinline__ uint4 hcu_fp4x16_to_fp8x16(const uint2& packed,
                                                      unsigned expo) {
    const uint2 t0 = hcu_fp4x8_table<0>(expo);
    const uint2 t1 = hcu_fp4x8_table<1>(expo);
    const unsigned long long x =
        ((unsigned long long)packed.y << 32) | packed.x;

    uint4 r;
    r.x = __builtin_amdgcn_perm(t0.y, t0.x, (unsigned)x & 0x07070707u);
    r.y = __builtin_amdgcn_perm(t0.y, t0.x,
                                ((unsigned)x >> 4) & 0x07070707u);
    r.z = __builtin_amdgcn_perm(t1.y, t1.x,
                                (unsigned)(x >> 32) & 0x07070707u);
    r.w = __builtin_amdgcn_perm(t1.y, t1.x,
                                (unsigned)(x >> 36) & 0x07070707u);

    const unsigned long long shifted = x << 4;
    r.x |= (unsigned)shifted & 0x80808080u;
    r.z |= (unsigned)(shifted >> 32) & 0x80808080u;
    r.y |= (unsigned)x & 0x80808080u;
    r.w |= (unsigned)(x >> 32) & 0x80808080u;
    return r;
}

// ---------------------------------------------------------------- per-channel
// One scale per output channel (applied by the epilogue), so the table is a
// constant and there is no per-fragment shift: sixteen nibbles -> sixteen E5M2
// bytes with four permutes, six selector ops and the sign insertion.
__device__ __forceinline__ uint4 hcu_code4x16_to_fp8x16(const uint2& packed) {
    const unsigned x0 = packed.x;
    const unsigned x1 = packed.y;

    const unsigned m0 = x0 & 0x07070707u;          // low-nibble magnitudes
    const unsigned h0 = (x0 >> 4) & 0x07070707u;   // high-nibble magnitudes
    const unsigned m1 = x1 & 0x07070707u;
    const unsigned h1 = (x1 >> 4) & 0x07070707u;

    uint4 r;
    // v_perm_b32: selector bytes 0..3 read the second operand, 4..7 the first.
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.x) : "v"((unsigned)HCU_FP4_LUT_HI),
                   "v"((unsigned)HCU_FP4_LUT_LO), "v"(m0));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.y) : "v"((unsigned)HCU_FP4_LUT_HI),
                   "v"((unsigned)HCU_FP4_LUT_LO), "v"(h0));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.z) : "v"((unsigned)HCU_FP4_LUT_HI),
                   "v"((unsigned)HCU_FP4_LUT_LO), "v"(m1));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.w) : "v"((unsigned)HCU_FP4_LUT_HI),
                   "v"((unsigned)HCU_FP4_LUT_LO), "v"(h1));

    // One 64-bit shift carries both low-nibble signs to bit 7; the high-nibble
    // signs are already bit 7.
    const unsigned long long x = ((unsigned long long)x1 << 32) | x0;
    const unsigned long long shifted = x << 4;
    r.x |= (unsigned)shifted & 0x80808080u;
    r.z |= (unsigned)(shifted >> 32) & 0x80808080u;
    r.y |= x0 & 0x80808080u;
    r.w |= x1 & 0x80808080u;
    return r;
}
