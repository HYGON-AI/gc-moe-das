#pragma once

// MXFP4 (E2M1 codes + one UE8M0 scale per 32 K elements) to FP8 E4M3.
//
// E2M1 has a single mantissa bit, so every one of its eight magnitudes is
// representable in E4M3 without rounding:
//
//   magnitude   0    0.5   1.0   1.5   2.0   3.0   4.0   6.0
//   E4M3 byte  0x00  0x30  0x38  0x3C  0x40  0x44  0x48  0x4C
//
// Folding the UE8M0 block scale 2^(e-127) is a per-byte integer add on the
// E4M3 exponent field, which stays exact as long as the result is one of the
// E4M3 normals.  The packer owns that guarantee: it picks one power-of-two
// per output channel so that every folded exponent shifts by a value in
// [0, 6], which also keeps the byte-wise add carry-free (a negative shift
// would underflow a byte and carry into its neighbour).
//
// Zero magnitudes keep their sign: -0 stays 0x80.

// Eight E2M1 codes (one nibble each, 32 bits) -> eight E4M3 bytes (64 bits).
// The nibbles are expanded to bytes, then mapped with parallel bit operations:
// the E4M3 exponent for 2^exp2 * (1 + mant/2) is a constant plus exp2 and the
// mantissa lands in bit 2, so no table is needed.
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8_bits(
        unsigned x) {
    // Step 1: expand eight nibbles into eight bytes.
    unsigned long long v = x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
    v = (v | (v << 8)) & 0x00FF00FF00FF00FFull;
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0Full;

    // Step 2: parallel bit operations on the expanded nibbles.
    const unsigned long long u = v >> 1;
    const unsigned long long w = v >> 2;
    constexpr unsigned long long L = 0x0101010101010101ull;

    // E4M3 exponent duplication bit (0.5 and 1.0 share the E2M1 exponent 0).
    const unsigned long long t = (~w & (u | v)) & L;
    // E4M3 mantissa bit.
    const unsigned long long c = (v & (u | w)) & L;

    // Step 3: assemble the eight FP8 bytes.
    return ((v & 0x0C0C0C0C0C0C0C0Cull) << 4) | (t * 0x30ull) |
           (((v & 0x0202020202020202ull) | c) << 2);
}

// 0xFF in every byte whose E2M1 MAGNITUDE is non-zero.  Keyed on the magnitude
// so that code 8 (negative zero) keeps its sign but gains no exponent.
__device__ __forceinline__ unsigned long long hcu_fp4x8_nonzero_mask(
        unsigned long long expanded) {
    const unsigned long long m = expanded & 0x0707070707070707ull;
    const unsigned long long nz =
        (m | (m >> 1) | (m >> 2)) & 0x0101010101010101ull;
    return nz * 0xFFull;
}

// Fold the block scale (a non-negative exponent shift, see the contract above)
// into eight already-converted bytes, keeping the sign of the zero elements.
__device__ __forceinline__ unsigned long long hcu_fp4x8_fold_scale(
        unsigned long long fp8, unsigned long long nonzero, int exp_shift) {
    const unsigned long long add =
        (unsigned long long)(unsigned)(exp_shift << 3) * 0x0101010101010101ull;
    return ((fp8 + add) & nonzero) | (fp8 & 0x8080808080808080ull);
}

// Eight nibbles + one block exponent shift -> eight E4M3 bytes.
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8(
        unsigned packed4, int exp_shift) {
    unsigned long long expanded = packed4;
    expanded = (expanded | (expanded << 16)) & 0x0000FFFF0000FFFFull;
    expanded = (expanded | (expanded << 8)) & 0x00FF00FF00FF00FFull;
    expanded = (expanded | (expanded << 4)) & 0x0F0F0F0F0F0F0F0Full;
    return hcu_fp4x8_fold_scale(hcu_fp4x8_to_fp8x8_bits(packed4),
                                hcu_fp4x8_nonzero_mask(expanded), exp_shift);
}

// The register-direct kernels consume 32 fp8 bytes per K32 step as two uint4s,
// each holding two 8-byte B fragments (N16 tiles 0/1 and 2/3).  In MXFP4 those
// 32 elements are 16 bytes of nibbles and each fragment needs its own per-row
// block exponent shift.
struct hcu_fp4x32 {
    uint4 lo;   // B fragments of N16 tiles 0 and 1
    uint4 hi;   // B fragments of N16 tiles 2 and 3
};

__device__ __forceinline__ hcu_fp4x32 hcu_fp4x32_to_fp8x32(
        const uint4& packed, int e0, int e1, int e2, int e3) {
    hcu_fp4x32 out;
    const unsigned long long f0 = hcu_fp4x8_to_fp8x8(packed.x, e0);
    const unsigned long long f1 = hcu_fp4x8_to_fp8x8(packed.y, e1);
    const unsigned long long f2 = hcu_fp4x8_to_fp8x8(packed.z, e2);
    const unsigned long long f3 = hcu_fp4x8_to_fp8x8(packed.w, e3);
    out.lo = make_uint4((unsigned)f0, (unsigned)(f0 >> 32), (unsigned)f1,
                        (unsigned)(f1 >> 32));
    out.hi = make_uint4((unsigned)f2, (unsigned)(f2 >> 32), (unsigned)f3,
                        (unsigned)(f3 >> 32));
    return out;
}

// Sixteen nibbles (one uint2, 16 elements = the two 8-byte B fragments a lane
// consumes per N32 block) -> one uint4 of E4M3 bytes.  The nibble array is the
// FP8 element order with element pairs packed, so bytes 0..3 are the first
// fragment and bytes 4..7 the second.
__device__ __forceinline__ uint4 hcu_fp4x16_to_fp8x16(const uint2& packed,
                                                      int e0, int e1) {
    const unsigned long long f0 = hcu_fp4x8_to_fp8x8(packed.x, e0);
    const unsigned long long f1 = hcu_fp4x8_to_fp8x8(packed.y, e1);
    return make_uint4((unsigned)f0, (unsigned)(f0 >> 32), (unsigned)f1,
                      (unsigned)(f1 >> 32));
}
