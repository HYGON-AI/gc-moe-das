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
    buf_load = '1' if os.environ.get('GC_MOE_HCU_BUF_LOAD') == '1' else '0'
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
    library.hcu_fp8_gemm_l1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_fp8_gemm_l1.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds.argtypes = list(library.hcu_fp8_gemm_small.argtypes)
    library.hcu_fp8_gemm_lds.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_lds.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_fp8_gemm_l1_lds.restype = ctypes.c_int

    library.hcu_fp8_gemm_l1_part.argtypes = list(library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_part.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_fastd.argtypes = list(library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_fastd.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n64.argtypes = list(library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n64.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n128.argtypes = list(library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n128.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_reg.argtypes = list(library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_reg.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_reg_part.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_reg_part.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_reg_static.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_reg_static.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_reg_fastd.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_reg_fastd.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_reg_fastd.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_reg_fastd.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_reg.argtypes = list(library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_reg.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_sk4k4.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_sk4k4.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_sk4k4.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_sk4k4.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n64x.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n64x.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_n64x.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_n64x.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n96.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n96.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_n96.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_n96.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n128x.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n128x.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_n128x.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_n128x.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n96m.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n96m.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_n128m.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_n128m.restype = ctypes.c_int
    library.hcu_fp8_gemm_l1_n96h.argtypes = list(
        library.hcu_fp8_gemm_l1_lds.argtypes)
    library.hcu_fp8_gemm_l1_n96h.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_n128mt3.argtypes = list(
        library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_n128mt3.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_static.argtypes = list(library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_static.restype = ctypes.c_int
    library.hcu_fp8_gemm_lds_fastd.argtypes = list(library.hcu_fp8_gemm_lds.argtypes)
    library.hcu_fp8_gemm_lds_fastd.restype = ctypes.c_int
    library.hcu_fp8_gemm_grouped.argtypes = list(library.hcu_fp8_gemm.argtypes)
    library.hcu_fp8_gemm_grouped.restype = ctypes.c_int
    library.hcu_fp8_gemm_grouped_lds.argtypes = list(library.hcu_fp8_gemm.argtypes)
    library.hcu_fp8_gemm_grouped_lds.restype = ctypes.c_int
    library.hcu_copy_inputs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_copy_inputs.restype = ctypes.c_int
    library.hcu_swiglu_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p]
    library.hcu_swiglu_fp8.restype = ctypes.c_int
    library.hcu_quantize_rows.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_quantize_rows.restype = ctypes.c_int
    library.hcu_w4a8_gemm.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_w4a8_gemm.restype = ctypes.c_int
    library.hcu_swiglu_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    library.hcu_swiglu_quant.restype = ctypes.c_int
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
    library.hcu_publish_wait.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p]
    library.hcu_publish_wait.restype = ctypes.c_int
    library.hcu_wait_done.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p]
    library.hcu_wait_done.restype = ctypes.c_int
    library.hcu_gather_ids.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_gather_ids.restype = ctypes.c_int
    library.hcu_count_routes.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_count_routes.restype = ctypes.c_int
    library.hcu_prefix_offsets.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_prefix_offsets.restype = ctypes.c_int
    library.hcu_build_routes.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_build_routes.restype = ctypes.c_int
    library.hcu_gather_rows_fp8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p]
    library.hcu_gather_rows_fp8.restype = ctypes.c_int
    library.hcu_scatter_contrib.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p]
    library.hcu_scatter_contrib.restype = ctypes.c_int
    library.hcu_combine_owners.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    library.hcu_combine_owners.restype = ctypes.c_int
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