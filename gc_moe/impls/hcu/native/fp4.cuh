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
// E4M3 exponent field, which is exact while the result stays one of the E4M3
// normals.  The packer owns that guarantee: it picks one power of two per
// output channel so every folded exponent shifts by 0..6, which also keeps the
// byte add carry-free.  Zero magnitudes keep their sign, so -0 stays 0x80.

// ---------------------------------------------------------------- v1: 64-bit
// Eight E2M1 codes (one nibble each, 32 bits) -> eight E4M3 bytes (64 bits).
// Expands the nibbles to bytes, then maps the four code bits with parallel bit
// operations: the E4M3 exponent of 2^exp2 * (1 + mant/2) is a constant plus
// exp2 and the mantissa lands in bit 2, so no table is needed.
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8_bits(
        unsigned x) {
    unsigned long long v = x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
    v = (v | (v << 8)) & 0x00FF00FF00FF00FFull;
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0Full;

    const unsigned long long u = v >> 1;
    const unsigned long long w = v >> 2;
    constexpr unsigned long long L = 0x0101010101010101ull;
    // Flags the bytes that carry the 0x30 base: every exp2 >= 1, plus the 0.5
    // code, because 0.5 and 1.0 share the E2M1 exponent 0.
    const unsigned long long t = (~w & (u | v)) & L;
    const unsigned long long c = (v & (u | w)) & L;
    return ((v & 0x0C0C0C0C0C0C0C0Cull) << 4) | (t * 0x30ull) |
           (((v & 0x0202020202020202ull) | c) << 2);
}

// ---------------------------------------------------------------- v2: 32-bit
// Four E2M1 codes held one per byte -> four E4M3 bytes: the same bit algebra
// as the 64-bit path, on 32 bits.
__device__ __forceinline__ unsigned hcu_fp4x4_to_fp8x4(unsigned v) {
    const unsigned u = v >> 1;
    const unsigned w = v >> 2;
    constexpr unsigned L = 0x01010101u;
    const unsigned t = (~w & (u | v)) & L;
    const unsigned c = (v & (u | w)) & L;
    return ((v & 0x0C0C0C0Cu) << 4) | (t * 0x30u) |
           (((v & 0x02020202u) | c) << 2);
}

// Eight nibbles -> eight E4M3 bytes by splitting the even elements (low
// nibbles) from the odd ones, converting four of each and re-interleaving with
// two byte permutes.  That replaces the three-step nibble expansion with two
// instructions.  Bit-identical to hcu_fp4x8_to_fp8x8_bits.
__device__ __forceinline__ int2 hcu_fp4x8_to_fp8x8_bits_v2(unsigned x) {
    const unsigned even = hcu_fp4x4_to_fp8x4(x & 0x0F0F0F0Fu);
    const unsigned odd = hcu_fp4x4_to_fp8x4((x >> 4) & 0x0F0F0F0Fu);
    int2 out;
    // Byte i of the selector picks one of the eight source bytes: 0..3 are the
    // even word, 4..7 the odd one.
    out.x = __builtin_amdgcn_perm(odd, even, 0x05010400u);   // e0 o0 e1 o1
    out.y = __builtin_amdgcn_perm(odd, even, 0x07030602u);   // e2 o2 e3 o3
    return out;
}

// ---------------------------------------------------------- block scale fold
// 0x30 base already applied; add the (non-negative) block exponent shift to
// every byte and keep the sign of the zero elements.
__device__ __forceinline__ unsigned long long hcu_fp4x8_fold_scale(
        unsigned long long fp8, unsigned long long nonzero, int exp_shift) {
    const unsigned long long add =
        (unsigned long long)(unsigned)(exp_shift << 3) * 0x0101010101010101ull;
    return ((fp8 + add) & nonzero) | (fp8 & 0x8080808080808080ull);
}

// 0xFF in every byte whose magnitude part is non-zero, from the expanded code
// bytes.  Keyed on the magnitude so code 8 (negative zero) gains no exponent.
__device__ __forceinline__ unsigned long long hcu_fp4x8_nonzero_mask(
        unsigned long long expanded) {
    const unsigned long long m = expanded & 0x0707070707070707ull;
    const unsigned long long nz =
        (m | (m >> 1) | (m >> 2)) & 0x0101010101010101ull;
    return nz * 0xFFull;
}

// Same mask computed from the converted bytes: bit 7 of ((b & 0x7F) + 0x7F) is
// set exactly when the byte's magnitude part is non-zero.
__device__ __forceinline__ unsigned long long hcu_fp4x8_nonzero_from_fp8(
        unsigned long long fp8) {
    const unsigned long long m7 = fp8 & 0x7F7F7F7F7F7F7F7Full;
    return ((((m7 + 0x7F7F7F7F7F7F7F7Full) | m7) & 0x8080808080808080ull) >> 7) *
           0xFFull;
}

// ------------------------------------------------------------- scale-folded
// Eight nibbles + one block exponent shift -> eight E4M3 bytes (64 bits).
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8(
        unsigned packed4, int exp_shift) {
    unsigned long long expanded = packed4;
    expanded = (expanded | (expanded << 16)) & 0x0000FFFF0000FFFFull;
    expanded = (expanded | (expanded << 8)) & 0x00FF00FF00FF00FFull;
    expanded = (expanded | (expanded << 4)) & 0x0F0F0F0F0F0F0F0Full;
    return hcu_fp4x8_fold_scale(hcu_fp4x8_to_fp8x8_bits(packed4),
                                hcu_fp4x8_nonzero_mask(expanded), exp_shift);
}

// v2 form: no nibble expansion, the zero mask comes from the fp8 bytes.
__device__ __forceinline__ unsigned long long hcu_fp4x8_to_fp8x8_v2(
        unsigned packed4, int exp_shift) {
    const int2 f = hcu_fp4x8_to_fp8x8_bits_v2(packed4);
    const unsigned long long fp8 =
        ((unsigned long long)(unsigned)f.y << 32) | (unsigned)f.x;
    return hcu_fp4x8_fold_scale(fp8, hcu_fp4x8_nonzero_from_fp8(fp8),
                                exp_shift);
}

// --------------------------------------------------------------- kernel glue
// Sixteen nibbles (one uint2 = the two 8-byte B fragments a lane consumes per
// N32 block) -> one uint4 of E4M3 bytes.  The nibble array is the FP8 element
// order with element pairs packed, so bytes 0..3 are the first fragment and
// bytes 4..7 the second.
__device__ __forceinline__ uint4 hcu_fp4x16_to_fp8x16(const uint2& packed,
                                                      int e0, int e1) {
    const unsigned long long f0 = hcu_fp4x8_to_fp8x8_v2(packed.x, e0);
    const unsigned long long f1 = hcu_fp4x8_to_fp8x8_v2(packed.y, e1);
    return make_uint4((unsigned)f0, (unsigned)(f0 >> 32), (unsigned)f1,
                      (unsigned)(f1 >> 32));
}
