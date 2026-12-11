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
// Multiplying by the UE8M0 block scale 2^(e-127) only shifts the E4M3 exponent
// field, so it is a per-byte add of ((e - 127) << 3).  The shift is folded into
// the lookup table instead of the converted bytes: the permute then emits the
// final bytes and there is no second pass over the output.  The zero entry must
// stay zero (0 * 2^s == 0), so only the three non-zero bytes of the low half of
// the table are offset.  The packer stores the shift *pre-scaled* by 8, so the
// kernel never shifts it.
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
// The packer also guarantees the folded exponent stays in [0, 6] (one power of
// two per output channel), which keeps every byte inside the E4M3 normals and
// makes the byte-wise add carry-free.  Zero magnitudes keep their sign, so -0
// stays 0x80.

#define HCU_FP4_LUT_LO 0x3C383000u   // magnitudes 0..3
#define HCU_FP4_LUT_HI 0x4C484440u   // magnitudes 4..7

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
// N32 block) -> one uint4 of E4M3 bytes.  ``expo`` carries this fragment pair's
// two block shifts in bytes 0 and 1.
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