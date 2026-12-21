# GC MoE

## Git workflow

- Push changes only to feature branches. Merge changes into `main` through a pull request.

## Build

- Use [requirements.txt](requirements.txt) for CUDA dependency versions. Use the Sail SDK environment for PPU work. Use DTK/ROCm for HCU work; the HCU default backend is native MXFP4 (K32 block scales), and the optional `deepgemm` backend uses a gfx938 DeepGEMM W4A8/W8A8 wheel.
- Run `bash build.sh` from the repository root to build the Python wheel. The wheel contains all backends. CUDA and PPU device kernels are JIT-compiled on first use; the HCU default native path compiles `impls/hcu/hip/decode.cu` on first use, and the optional HCU DeepGEMM path links precompiled gfx938 kernels.

## Code organization

- Give each new operator API its own implementation and tests. Share only low-level instruction primitives across operators.
- Keep tests and benchmarks in the matching backend directory under `tests/` and `benchmarks/`. Blackwell FP8/FP4, NVFP4, and Kimi K3 suites belong under `sm100/`.

## Validation

- Run the relevant suite on the target hardware. For a default GLM5.2 accuracy check on eight Blackwell GPUs, run:

  ```bash
  bash scripts/run.sh 8 test --models glm5.2 --test-categories default
  ```

- For Sail, use `scripts/run_ppu.sh` for routed decode or `scripts/run_ppu_se.sh` for fused shared experts.
- For HCU (gfx938), use `scripts/run_hcu.sh`. Select `--native` (default, MXFP4 K32) or `--deepgemm`; the native path uses HIP FP8 MMA kernels and HIP IPC peer buffers compiled from `gc_moe/impls/hcu/hip/decode.cu`.
- See the [accuracy and performance guide](docs/README.md#tests-and-benchmarks) for backend-specific commands and benchmark settings.
