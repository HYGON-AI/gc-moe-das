"""Workspace ownership and stream resources for HCU gfx938 GC MoE.

Two compute backends share this workspace contract:

* ``native`` (default) runs the PPU-style dispatch -> local expert -> combine
  path with the HIP kernels compiled from ``impls/hcu/hip/decode.cu`` and
  MXFP4 K32-block-scale weights by default.
* ``deepgemm`` owns the peer-visible buffer and launches the DeepGEMM MegaMoE
  kernel.

The backend is selected with ``GC_MOE_HCU_BACKEND`` before weights are packed
and before the workspace is created.
"""

from operator import index
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..eco.meta import validate_eplb_meta
from ..impls.hcu import mega
from ..impls.hcu.backend import selected_backend
from ..impls.hcu.hip import loader as hip_loader
from ..layout.hcu_gc_moe import HCUBufferLayout, check_weight_dimensions


def _align(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class HCUGCSymmBuffer:
    """Caller-staged inputs plus the selected HCU decode workspace."""

    def __init__(self, group, num_experts, num_max_tokens_per_rank, num_topk,
                 hidden, intermediate_hidden, activation='swiglu', num_shared_experts=0,
                 *, cache_dir=None, graph_safe=False, routed_precision=None,
                 shared_fp8_fp8_ptpc=None, routed_fp8=None, shared_fp8=None,
                 eplb_meta=None, num_logical_experts=None):
        if routed_precision is None:
            routed_precision = 'fp8_fp4' if routed_fp8 else 'fp4_fp4'
        elif routed_fp8 is not None and (routed_precision == 'fp8_fp4') != routed_fp8:
            raise ValueError('conflicting routed precision settings')
        if routed_precision not in ('fp4_fp4', 'fp8_fp4'):
            raise ValueError('routed_precision must be fp4_fp4 or fp8_fp4')
        if shared_fp8_fp8_ptpc is None:
            shared_fp8_fp8_ptpc = False if shared_fp8 is None else shared_fp8
        elif shared_fp8 is not None and shared_fp8_fp8_ptpc != shared_fp8:
            raise ValueError('conflicting shared precision settings')

        capacity = num_max_tokens_per_rank
        ranks = group.size()
        if (isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1
                or not 1 <= ranks <= 64
                or not ranks <= num_experts <= 65535 or num_experts % ranks
                or not 1 <= num_topk <= min(16, num_experts)
                or activation != 'swiglu' or num_shared_experts not in (0, 1)
                or bool(num_shared_experts) != shared_fp8_fp8_ptpc):
            raise ValueError('invalid decode capacity, EP size, activation or shared-expert configuration')
        if torch.cuda.is_current_stream_capturing():
            raise ValueError('allocate the workspace outside graph capture')
        check_weight_dimensions(hidden, intermediate_hidden)

        self.group = group
        self.rank_idx = group.rank()
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_max_tokens_per_rank = capacity
        self.num_shared_experts = num_shared_experts
        self.routed_precision = routed_precision
        self.graph_safe = bool(graph_safe)
        self.backend = selected_backend()
        self._device = torch.device('cuda', torch.cuda.current_device())
        self.eplb_meta = None
        self.num_logical_experts = num_experts
        self.phy2log = None
        if eplb_meta is not None or num_logical_experts is not None:
            if eplb_meta is None or num_logical_experts is None:
                raise ValueError('eplb_meta and num_logical_experts must be given together')
            if self.backend != 'native':
                raise ValueError('fused EPLB needs the native HCU backend')
            if ranks != 8:
                raise ValueError('fused EPLB supports 8 ranks only')
            logical = index(num_logical_experts)
            if isinstance(logical, bool) or logical <= 0:
                raise ValueError('num_logical_experts must be positive')
            self.phy2log = validate_eplb_meta(eplb_meta, num_experts, logical, ranks)
            self.eplb_meta = eplb_meta.to(device=self._device).contiguous()
            self.num_logical_experts = logical
        self.layout = HCUBufferLayout(ranks, num_experts, capacity, num_topk,
                                      hidden, intermediate_hidden)
        self._cache_dir = Path(cache_dir or Path.home() / '.cache/gc_moe/hcu').expanduser().resolve()
        self._comm = group
        self._gpu_comm = False

        device = self._device
        self._mega = None
        self._mega_capacity = None
        self._native_lib = None
        self._native_contrib = None
        self._native_local_contrib = None
        self._native_x = None
        self._native_x_scale = None
        self._native_gate_up = None
        self._native_act = None
        self._native_act_q = None
        self._native_act_scale = None
        self._native_down = None
        self._native_ids_g = None
        self._native_route_counts = None
        self._native_route_offsets = None
        self._native_route_src = None
        self._native_route_token = None
        self._native_route_slot = None
        self._ipc_state = None

        if self.backend == 'deepgemm':
            # DeepGEMM owns the peer-visible buffer.  Pad the capacity so the
            # launcher's token alignment is independent of the caller's bound.
            self._mega_capacity = _align(capacity, 64)
            self._mega = mega.create_buffer(group, num_experts, self._mega_capacity,
                                            num_topk, hidden, intermediate_hidden)
        else:
            max_routes = capacity * ranks * num_topk
            self._native_lib = hip_loader.load(self._cache_dir)
            # The all-reduce stays on the host because the accuracy suite uses
            # gloo; the per-rank local slice is copied to the GPU for combine.
            self._native_contrib = torch.zeros(
                (ranks, capacity, num_topk, hidden), dtype=torch.float32,
                device=(device if self._gpu_comm else 'cpu'))
            self._native_local_contrib = torch.empty(
                (capacity, num_topk, hidden), dtype=torch.float32, device=device)
            self._native_x = torch.empty((max_routes + 16, hidden), dtype=torch.uint8, device=device)
            self._native_x_scale = torch.empty((max_routes + 16,), dtype=torch.float32, device=device)
            self._native_gate_up = torch.empty(
                (max_routes, 2 * intermediate_hidden), dtype=torch.bfloat16, device=device)
            self._native_act = torch.empty(
                (max_routes, intermediate_hidden), dtype=torch.bfloat16, device=device)
            self._native_act_q = torch.empty(
                (max_routes, intermediate_hidden), dtype=torch.uint8, device=device)
            self._native_act_scale = torch.empty(
                (max_routes,), dtype=torch.float32, device=device)
            self._native_down = torch.empty(
                (max_routes, hidden), dtype=torch.bfloat16, device=device)
            self._native_ids_g = torch.empty(
                (ranks, capacity, num_topk), dtype=torch.int16, device=device)
            self._native_route_counts = torch.empty(
                (self.layout.local_experts,), dtype=torch.int32, device=device)
            self._native_route_offsets = torch.empty(
                (self.layout.local_experts + 1,), dtype=torch.int32, device=device)
            self._native_route_src = torch.empty(
                (max_routes,), dtype=torch.int32, device=device)
            self._native_route_token = torch.empty(
                (max_routes,), dtype=torch.int32, device=device)
            self._native_route_slot = torch.empty(
                (max_routes,), dtype=torch.int32, device=device)
            from ..impls.hcu.hip import ipc
            self._ipc_state = ipc.setup(self)

        self.x = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
        self.topk_idx = torch.full((capacity, num_topk), -1, dtype=torch.int64, device=device)
        self.topk_weights = torch.zeros((capacity, num_topk), dtype=torch.float32, device=device)
        self.shared_x = None
        self.shared_x_sf = None
        self._se_cache = None
        if num_shared_experts:
            self.shared_x = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
        self._destroyed = False
        dist.barrier(group)

    @property
    def routed_fp8(self):
        """Compatibility view of the routed activation mode."""
        return self.routed_precision == 'fp8_fp4'

    @property
    def device(self):
        return self._device

    def destroy(self):
        if self._destroyed:
            return
        self._destroyed = True
        if self._mega is not None:
            self._mega.destroy()
            self._mega = None
        self.x = None
        self.topk_idx = None
        self.topk_weights = None
        self.shared_x = None
        self.shared_x_sf = None
        self._se_cache = None
        self._native_lib = None
        self._native_contrib = None
        self._native_local_contrib = None
        self._native_x = None
        self._native_x_scale = None
        self._native_gate_up = None
        self._native_act = None
        self._native_act_q = None
        self._native_act_scale = None
        self._native_down = None
        self.eplb_meta = None
        state, self._ipc_state = self._ipc_state, None
        if state is not None:
            from ..impls.hcu.hip import ipc
            ipc.destroy(state)