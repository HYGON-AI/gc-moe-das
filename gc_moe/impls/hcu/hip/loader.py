"""Compile and bind the native HCU HIP decode library at first use."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


_LIBRARIES = {}


def _compiler() -> str:
    candidates = (
        os.environ.get('GC_MOE_HIPCC'),
        shutil.which('hipcc'),
        '/opt/dtk/bin/hipcc',
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise RuntimeError(
        'native HCU GC MoE needs hipcc; source /opt/dtk/env.sh or set GC_MOE_HIPCC')


def _arch() -> str:
    return os.environ.get('GC_MOE_HCU_ARCH', 'gfx938').strip() or 'gfx938'


def _build(cache_dir: Path, source: Path) -> ctypes.CDLL:
    compiler = _compiler()
    # MUBUF buffer_load is the default: it wins 4-7% on the per-channel
    # 4-bit path and is neutral on MXFP4 (see docs/hcu).
    buf_load = '0' if os.environ.get('GC_MOE_HCU_BUF_LOAD') == '0' else '1'
    flags = ('-std=c++17', '-O3', f'--offload-arch={_arch()}', '-shared', '-fPIC',
             '-fno-fast-math', '-ffp-contract=off',
             f'-DHCU_BUF_LOAD={buf_load}')
    key = hashlib.sha256()
    key.update(repr(flags).encode())
    key.update(compiler.encode())
    key.update(str(Path(compiler).stat().st_mtime_ns).encode())
    for path in (source, *sorted(source.parent.glob('*.cuh'))):
        key.update(path.name.encode())
        key.update(path.read_bytes())
    cache_dir.mkdir(parents=True, exist_ok=True)
    library = cache_dir / f'{source.stem}-{key.hexdigest()[:20]}.so'
    with library.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                temporary = Path(tmp) / library.name
                subprocess.run([compiler, *flags, str(source), '-o', str(temporary)],
                               check=True)
                temporary.replace(library)
    return ctypes.CDLL(str(library))


def _bind(library: ctypes.CDLL) -> ctypes.CDLL:
    library.hcu_quantize_rows_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_quantize_rows_fp8.restype = ctypes.c_int
    library.hcu_quantize_routes_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_quantize_routes_fp8.restype = ctypes.c_int
    library.hcu_fp8_gemm.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_fp8_gemm.restype = ctypes.c_int
    library.hcu_fp8_gemm_small.argtypes = list(library.hcu_fp8_gemm.argtypes)
    library.hcu_fp8_gemm_small.restype = ctypes.c_int
    library.hcu_gemm_l1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_gemm_l1.restype = ctypes.c_int
    library.hcu_gemm_l2.argtypes = list(library.hcu_fp8_gemm_small.argtypes)
    library.hcu_gemm_l2.restype = ctypes.c_int
    library.hcu_gemm_l1_lds.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_gemm_l1_lds.restype = ctypes.c_int

    library.hcu_gemm_l1_reg.argtypes = list(library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_reg.restype = ctypes.c_int
    library.hcu_gemm_l2_reg.argtypes = list(library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_reg.restype = ctypes.c_int
    library.hcu_gemm_l1_n32_sk.argtypes = list(
        library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_n32_sk.restype = ctypes.c_int
    library.hcu_gemm_l2_n32_sk.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n32_sk.restype = ctypes.c_int
    library.hcu_gemm_l1_n64_mxfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    library.hcu_gemm_l1_n64_mxfp4.restype = ctypes.c_int
    library.hcu_gemm_l2_n64_mxfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_gemm_l2_n64_mxfp4.restype = ctypes.c_int
    library.hcu_gemm_l2_n64_mxfp4_scatter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int]
    library.hcu_gemm_l2_n64_mxfp4_scatter.restype = ctypes.c_int
    library.hcu_gemm_l1_n128_mxfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    library.hcu_gemm_l1_n128_mxfp4.restype = ctypes.c_int
    library.hcu_gemm_l1_n128_mt2_mxfp4.argtypes = list(
        library.hcu_gemm_l1_n128_mxfp4.argtypes)
    library.hcu_gemm_l1_n128_mt2_mxfp4.restype = ctypes.c_int
    library.hcu_gemm_l2_n128_mxfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_gemm_l2_n128_mxfp4.restype = ctypes.c_int
    library.hcu_gemm_l2_n128_mt2_mxfp4.argtypes = list(
        library.hcu_gemm_l2_n128_mxfp4.argtypes)
    library.hcu_gemm_l2_n128_mt2_mxfp4.restype = ctypes.c_int
    for _name in ("hcu_gemm_l1_n128_matload_mxfp4",
                  "hcu_gemm_l2_n128_matload_mxfp4",
                  "hcu_gemm_l1_n128_matload128_mxfp4",
                  "hcu_gemm_l2_n128_matload128_mxfp4"):
        _t = (library.hcu_gemm_l1_n128_mxfp4.argtypes
              if "_l1_" in _name else library.hcu_gemm_l2_n128_mxfp4.argtypes)
        getattr(library, _name).argtypes = list(_t)
        getattr(library, _name).restype = ctypes.c_int
    library.hcu_gemm_l1_n64.argtypes = list(
        library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_n64.restype = ctypes.c_int
    library.hcu_gemm_l2_n64.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n64.restype = ctypes.c_int
    library.hcu_gemm_l2_n64_scatter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int]
    library.hcu_gemm_l2_n64_scatter.restype = ctypes.c_int
    library.hcu_gemm_l1_n128.argtypes = list(
        library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_n128.restype = ctypes.c_int
    library.hcu_gemm_l2_n128.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n128.restype = ctypes.c_int
    library.hcu_gemm_l1_n128_mt2.argtypes = list(
        library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_n128_mt2.restype = ctypes.c_int
    library.hcu_gemm_l2_n128_mt2.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n128_mt2.restype = ctypes.c_int
    library.hcu_gemm_l2_n128_mt3.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n128_mt3.restype = ctypes.c_int
    library.hcu_gemm_l2_n128_mt3i.argtypes = list(
        library.hcu_gemm_l2.argtypes)
    library.hcu_gemm_l2_n128_mt3i.restype = ctypes.c_int
    library.hcu_gemm_l1_n128_hybrid.argtypes = list(
        library.hcu_gemm_l1_lds.argtypes)
    library.hcu_gemm_l1_n128_hybrid.restype = ctypes.c_int
    # Per-channel 4-bit entries: same signatures as the FP8 kernels (one nibble
    # stream + one scale per output channel).
    for _name in ('hcu_gemm_l1_n64_code4', 'hcu_gemm_l1_n128_code4',
                  'hcu_gemm_l1_n128_mt2_code4'):
        getattr(library, _name).argtypes = list(library.hcu_gemm_l1_lds.argtypes)
        getattr(library, _name).restype = ctypes.c_int
    for _name in ('hcu_gemm_l2_n64_code4', 'hcu_gemm_l2_n128_code4',
                  'hcu_gemm_l2_n128_mt2_code4'):
        getattr(library, _name).argtypes = list(library.hcu_gemm_l2.argtypes)
        getattr(library, _name).restype = ctypes.c_int
    library.hcu_gemm_l2_n64_code4_scatter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int]
    library.hcu_gemm_l2_n64_code4_scatter.restype = ctypes.c_int
    # Per-channel 4-bit entries: same signatures as the FP8 kernels (one nibble
    # stream + one scale per output channel).
    for _name in ('hcu_gemm_l1_n64_code4', 'hcu_gemm_l1_n128_code4',
                  'hcu_gemm_l1_n128_mt2_code4'):
        getattr(library, _name).argtypes = list(library.hcu_gemm_l1_lds.argtypes)
        getattr(library, _name).restype = ctypes.c_int
    for _name in ('hcu_gemm_l2_n64_code4', 'hcu_gemm_l2_n128_code4',
                  'hcu_gemm_l2_n128_mt2_code4'):
        getattr(library, _name).argtypes = list(library.hcu_gemm_l2.argtypes)
        getattr(library, _name).restype = ctypes.c_int
    library.hcu_gemm_l2_n64_code4_scatter.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int]
    library.hcu_gemm_l2_n64_code4_scatter.restype = ctypes.c_int
    library.hcu_fp8_gemm_grouped.argtypes = list(library.hcu_fp8_gemm.argtypes)
    library.hcu_fp8_gemm_grouped.restype = ctypes.c_int
    library.hcu_fp8_gemm_grouped_lds.argtypes = list(library.hcu_fp8_gemm.argtypes)
    library.hcu_fp8_gemm_grouped_lds.restype = ctypes.c_int
    library.hcu_quantize_rows_fp8_ids.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p]
    library.hcu_quantize_rows_fp8_ids.restype = ctypes.c_int
    library.hcu_publish_ids_empty.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                          ctypes.c_void_p]
    library.hcu_publish_ids_empty.restype = ctypes.c_int
    library.hcu_swiglu_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_swiglu_fp8.restype = ctypes.c_int
    library.hcu_quantize_rows.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_quantize_rows.restype = ctypes.c_int
    library.hcu_combine.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_combine.restype = ctypes.c_int
    library.hcu_uncached_malloc.argtypes = [
        ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    library.hcu_uncached_malloc.restype = ctypes.c_void_p
    library.hcu_uncached_free.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    library.hcu_uncached_free.restype = None
    library.hcu_ipc_export.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.hcu_ipc_export.restype = ctypes.c_int
    library.hcu_ipc_open.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    library.hcu_ipc_open.restype = ctypes.c_int
    library.hcu_ipc_close.argtypes = [ctypes.c_void_p]
    library.hcu_ipc_close.restype = ctypes.c_int
    library.hcu_wait_done.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p]
    library.hcu_wait_done.restype = ctypes.c_int
    library.hcu_route_build.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_route_build.restype = ctypes.c_int
    library.hcu_dispatch_rows_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_dispatch_rows_fp8.restype = ctypes.c_int
    library.hcu_scatter_contrib.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_scatter_contrib.restype = ctypes.c_int
    library.hcu_combine_owners.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_combine_owners.restype = ctypes.c_int
    library.hcu_quantize_route_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_quantize_route_fp8.restype = ctypes.c_int
    return library


def load(cache_dir) -> ctypes.CDLL:
    source = Path(__file__).resolve().parent / 'decode.cu'
    stat = source.stat()
    key = (str(Path(cache_dir).resolve()), stat.st_mtime_ns, stat.st_size)
    library = _LIBRARIES.get(key)
    if library is None:
        library = _bind(_build(Path(cache_dir), source))
        _LIBRARIES[key] = library
    return library