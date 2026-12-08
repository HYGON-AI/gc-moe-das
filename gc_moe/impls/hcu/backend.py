"""Select the HCU MoE decode backend.

``deepgemm`` is the production path and remains the default.  ``native`` is
the PPU-style dispatch -> local expert -> combine implementation built from
the HIP kernels in this package.
"""

import os


def selected_backend() -> str:
    value = os.environ.get('GC_MOE_HCU_BACKEND', 'deepgemm').strip().lower()
    if value in ('deepgemm', 'deep_gemm', 'dg', 'mega'):
        return 'deepgemm'
    if value in ('native', 'hip', 'gc', 'hcu'):
        return 'native'
    raise ValueError(
        "GC_MOE_HCU_BACKEND must be 'deepgemm' or 'native', "
        f"got {value!r}")