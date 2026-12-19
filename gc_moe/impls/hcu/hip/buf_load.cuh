#pragma once

// Compile-time switch for the MUBUF buffer_load path in the native
// per-channel GEMM kernels.  The loader passes -DHCU_BUF_LOAD=1 unless
// GC_MOE_HCU_BUF_LOAD=0; it is the default because the 4-bit stream gains
// 4..7% from the 32-bit `offen` addressing (see docs/hcu).
#ifndef HCU_BUF_LOAD
#define HCU_BUF_LOAD 0
#endif

// gfx938 needs the asm `offen` form: the compiler builtin emits `idxen`,
// which ignores the per-lane index on this target.
struct __attribute__((packed)) hcu_buffer_resource {
    const void* ptr;
    uint32_t range;
    uint32_t config;
};

typedef int32_t hcu_i32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hcu_i32x4 hcu_make_buffer(const void* ptr) {
    hcu_buffer_resource res{ptr, 0xffffffffu, 0x00020000u};
    hcu_i32x4 r = __builtin_bit_cast(hcu_i32x4, res);
    r.x = __builtin_amdgcn_readfirstlane(r.x);
    r.y = __builtin_amdgcn_readfirstlane(r.y);
    r.z = __builtin_amdgcn_readfirstlane(r.z);
    r.w = __builtin_amdgcn_readfirstlane(r.w);
    return r;
}

__device__ __forceinline__ void hcu_buf_load16(
        uint4& v, hcu_i32x4 res, uint32_t off) {
    asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen offset:0"
                 : "=v"(v) : "v"(off), "s"(res) : "memory");
}

__device__ __forceinline__ void hcu_buf_load8(
        uint2& v, hcu_i32x4 res, uint32_t off) {
    asm volatile("buffer_load_dwordx2 %0, %1, %2, 0 offen offset:0"
                 : "=v"(v) : "v"(off), "s"(res) : "memory");
}

// The v_mov token makes the wait's output depend on the loaded register, so
// the compiler keeps the consumers after the wait.
__device__ __forceinline__ void hcu_buf_wait3(uint32_t& tok) {
    asm volatile("s_waitcnt vmcnt(3)\n\tv_mov_b32 %0, %0"
                 : "+v"(tok) : : "memory");
}

__device__ __forceinline__ void hcu_buf_wait0(uint32_t& tok) {
    asm volatile("s_waitcnt vmcnt(0)\n\tv_mov_b32 %0, %0"
                 : "+v"(tok) : : "memory");
}

// Full drain with no data operand, for the software-pipelined loops.  The
// token form above lets the register allocator copy the loaded register into
// the asm operand before the wait (e.g. v_mov tmp, raw before s_waitcnt), and
// the copy then reads the in-flight register: stale data.  Volatile inline
// asm is a scheduling boundary, so consumers stay after a bare wait.
__device__ __forceinline__ void hcu_buf_wait_all() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// Partial drain: allow N loads to still be in flight, so a consumer of the
// oldest loads can start before the rest arrive.  A macro because vmcnt needs
// an immediate and `#N` only stringifies macro parameters.
#define HCU_BUF_WAITN(N, TOK)                                            \
    asm volatile("s_waitcnt vmcnt(" #N ")\n\tv_mov_b32 %0, %0"          \
                 : "+v"(TOK) : : "memory")

// Compile-time index tag for the double-buffered 4-bit K loop: stage buffers
// are indexed with this instead of a runtime ping-pong, so every array slot is
// a register the compiler can name statically.
template <int V> struct hcu_buf_idx { static constexpr int value = V; };
