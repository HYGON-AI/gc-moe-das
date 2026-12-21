"""Select the HCU MoE decode backend.

``native`` is the default: the PPU-style dispatch -> local expert -> combine
implementation built from the in-repo HIP kernels (MXFP4 K32 weights by
default).  ``deepgemm`` selects the precompiled gfx938 DeepGEMM MegaMoE path.
"""

import os


def selected_backend() -> str:
    value = os.environ.get('GC_MOE_HCU_BACKEND', 'native').strip().lower()
    if value in ('deepgemm', 'deep_gemm', 'dg', 'mega'):
        return 'deepgemm'
    if value in ('native', 'hip', 'gc', 'hcu'):
        return 'native'
    raise ValueError(
        "GC_MOE_HCU_BACKEND must be 'deepgemm' or 'native', "
        f"got {value!r}")