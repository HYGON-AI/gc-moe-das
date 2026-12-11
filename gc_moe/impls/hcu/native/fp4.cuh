#pragma once

// MXFP4 (E2M1 codes + one UE8M0 scale per 32 K elements) to FP8 E4M3.
//
// E2M1 has a single mantissa bit, so every one of its eight magnitudes is
// representable in E4M3 without rounding; the byte table is
//
//   mag   0     1     2     3     4     5     6     7
//         0.0   0.5   1.0   1.5   2.0   3.0   4.0   6.0
//   0x00  0x30  0x38  0x3C  0x40  0x44  0x48  0x4C
//
// NIBBLE ORDER: for every group of eight consecutive elements the packer writes
// elements 0..3 into the LOW nibbles and 4..7 into the HIGH nibbles of the same
// four bytes, so a 32-bit word already splits into two ordered quads.
//
// Folding the UE8M0 block scale 2^(e-127) is a per-byte integer add on the E4M3
// exponent field, exact while the result stays one of the E4M3 normals.  The
// packer owns that guarantee: one power of two per output channel, so every
// folded exponent shifts by 0..6, which also keeps the byte add carry-free.
// Zero magnitudes keep their sign, so -0 stays 0x80.

// Magnitude table as eight E4M3 bytes, two halves for the byte permute.
#define HCU_FP4_LUT_LO 0x3C383000u   // magnitudes 0..3
#define HCU_FP4_LUT_HI 0x4C484440u   // magnitudes 4..7

// Sixteen codes (eight nibbles per word) -> sixteen E4M3 bytes.  Four byte
// permutes do the table lookup for all sixteen elements; the sign bits are
// moved into place with masks.  This is one instruction per element, against
// roughly two for the per-element bit algebra.
//
// v_perm_b32 selector bytes 0..3 read the second data operand and 4..7 the
// first, which is why the low table half is passed as the second operand.
__device__ __forceinline__ uint4 hcu_fp4x16_decode(unsigned long long x) {
    const unsigned x0 = (unsigned)x;
    const unsigned x1 = (unsigned)(x >> 32);

    const unsigned m0 = x0 & 0x07070707u;          // low nibbles of word 0
    const unsigned h0 = (x0 >> 4) & 0x07070707u;   // high nibbles of word 0
    const unsigned m1 = x1 & 0x07070707u;
    const unsigned h1 = (x1 >> 4) & 0x07070707u;

    uint4 r;
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.x) : "v"(HCU_FP4_LUT_HI), "v"(HCU_FP4_LUT_LO), "v"(m0));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.y) : "v"(HCU_FP4_LUT_HI), "v"(HCU_FP4_LUT_LO), "v"(h0));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.z) : "v"(HCU_FP4_LUT_HI), "v"(HCU_FP4_LUT_LO), "v"(m1));
    asm volatile("v_perm_b32 %0, %1, %2, %3"
                 : "=v"(r.w) : "v"(HCU_FP4_LUT_HI), "v"(HCU_FP4_LUT_LO), "v"(h1));

    r.x |= (x0 << 4) & 0x80808080u;   // low-nibble sign bit 3 -> bit 7
    r.y |= x0 & 0x80808080u;          // high-nibble sign is already at bit 7
    r.z |= (x1 << 4) & 0x80808080u;
    r.w |= x1 & 0x80808080u;
    return r;
}

// Fold the block scale (a non-negative exponent shift) into eight converted
// bytes, keeping the sign of the zero elements.
__device__ __forceinline__ unsigned long long hcu_fp4x8_fold_scale(
        unsigned long long fp8, unsigned long long nonzero, int exp_shift) {
    const unsigned long long add =
        (unsigned long long)(unsigned)(exp_shift << 3) * 0x0101010101010101ull;
    return ((fp8 + add) & nonzero) | (fp8 & 0x8080808080808080ull);
}

// 0xFF in every byte whose magnitude part is non-zero: bit 7 of
// ((b & 0x7F) + 0x7F) is set exactly when it is.
__device__ __forceinline__ unsigned long long hcu_fp4x8_nonzero(
        unsigned long long fp8) {
    const unsigned long long m7 = fp8 & 0x7F7F7F7F7F7F7F7Full;
    return ((((m7 + 0x7F7F7F7F7F7F7F7Full) | m7) & 0x8080808080808080ull) >> 7) *
           0xFFull;
}

// Eight elements (four bytes) + one block exponent -> eight E4M3 bytes.
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8(
        unsigned packed4, int exp_shift) {
    const uint4 d = hcu_fp4x16_decode(packed4);
    const unsigned long long fp8 =
        ((unsigned long long)d.y << 32) | d.x;
    return hcu_fp4x8_fold_scale(fp8, hcu_fp4x8_nonzero(fp8), exp_shift);
}

// Sixteen nibbles (one uint2 = the two 8-byte B fragments a lane consumes per
// N32 block) -> one uint4 of E4M3 bytes.  Bytes 0..3 of the nibble stream are
// the first fragment and 4..7 the second, and each fragment carries one block
// exponent.
__device__ __forceinline__ uint4 hcu_fp4x16_to_fp8x16(const uint2& packed,
                                                      int e0, int e1) {
    const unsigned long long x =
        ((unsigned long long)packed.y << 32) | packed.x;
    const uint4 d = hcu_fp4x16_decode(x);
    const unsigned long long f0 = ((unsigned long long)d.y << 32) | d.x;
    const unsigned long long f1 = ((unsigned long long)d.w << 32) | d.z;
    const unsigned long long s0 =
        hcu_fp4x8_fold_scale(f0, hcu_fp4x8_nonzero(f0), e0);
    const unsigned long long s1 =
        hcu_fp4x8_fold_scale(f1, hcu_fp4x8_nonzero(f1), e1);
    return make_uint4((unsigned)s0, (unsigned)(s0 >> 32), (unsigned)s1,
                      (unsigned)(s1 >> 32));
}
