"""HIP IPC peer memory for the native HCU backend.

Peer-visible buffers use uncached device memory and HIP IPC handles.  A
two-slot uncached flag array per rank carries the publish and done epochs;
device-side kernels wait on system-scope atomics so the decode path needs no
host barrier.
"""

import ctypes
from dataclasses import dataclass

import torch


def _check(lib, status, name):
    if status:
        raise RuntimeError(f'native HCU IPC {name} failed with HIP status {status}')


def _uncached(allocator, shape, dtype, device, pools):
    pool = torch.cuda.MemPool(allocator.allocator())
    with torch.cuda.use_mem_pool(pool):
        tensor = torch.empty(shape, dtype=dtype, device=device)
    pools.append(pool)
    return tensor


def _exchange(lib, tensor, ranks, rank, group, device):
    handle = (ctypes.c_ubyte * 64)()
    _check(lib, lib.hcu_ipc_export(ctypes.c_void_p(tensor.data_ptr()),
                                   ctypes.byref(handle)), 'export')
    handles = [None] * ranks
    torch.distributed.all_gather_object(handles, bytes(handle), group=group)
    pointers = []
    opened = []
    for peer in range(ranks):
        if peer == rank:
            pointers.append(tensor.data_ptr())
        else:
            pointer = ctypes.c_void_p()
            _check(lib, lib.hcu_ipc_open(ctypes.byref(pointer), handles[peer]), 'open')
            pointers.append(pointer.value)
            opened.append(pointer.value)
    table = torch.tensor(pointers, dtype=torch.int64, device=device)
    return table, opened


@dataclass
class State:
    lib: object
    x_all: torch.Tensor
    contrib: torch.Tensor
    flags: torch.Tensor
    ids_all: torch.Tensor
    route_owner: torch.Tensor
    peer_x: torch.Tensor
    peer_contrib: torch.Tensor
    peer_flags: torch.Tensor
    peer_ids: torch.Tensor
    allocator: object
    pools: list
    opened: list
    epoch: int = 0
    xs_all: object = None
    peer_xs: object = None


def setup(sym_buffer):
    lib = sym_buffer._native_lib
    ranks = sym_buffer.layout.ranks
    rank = sym_buffer.rank_idx
    capacity = sym_buffer.num_max_tokens_per_rank
    topk = sym_buffer.num_topk
    hidden = sym_buffer.hidden
    device = sym_buffer.device
    allocator = torch.cuda.memory.CUDAPluggableAllocator(
        lib._name, 'hcu_uncached_malloc', 'hcu_uncached_free')
    pools = []
    # The source quantizes its block once; peers pull fp8 codes + the row
    # scale instead of bf16, which halves the dispatch traffic.
    x_all = _uncached(allocator, (capacity, hidden), torch.uint8,
                      device, pools)
    xs_all = _uncached(allocator, (capacity,), torch.float32, device, pools)
    # The per-route down output is already bf16, so storing the contribution
    # in bf16 is exact and halves both the scatter and the combine traffic.
    contrib = _uncached(allocator, (ranks, capacity, topk, hidden),
                        torch.bfloat16, device, pools)
    # 0 = id table published, 1 = contributions done, 2 = activations written,
    # 3 = block completion counter reset by the last block (fused quantize+route).
    flags = _uncached(allocator, (4,), torch.int32, device, pools)
    flags.zero_()
    # Expert ids fit in 16 bits (<= 65535 experts), so the gathered table is
    # int16: half the dispatch metadata on the fabric and in the route build.
    ids_all = _uncached(allocator, (capacity, topk), torch.int16, device, pools)
    # Rank-local table of combine owners (one int16 per local route, -1 when
    # skipped), written by the quantize+route block and read by the combine.
    route_owner = torch.empty((capacity, topk), dtype=torch.int16,
                              device=device)
    peer_x, opened = _exchange(lib, x_all, ranks, rank, sym_buffer.group, device)
    peer_xs, o = _exchange(lib, xs_all, ranks, rank, sym_buffer.group, device)
    opened += o
    peer_contrib, o = _exchange(lib, contrib, ranks, rank, sym_buffer.group, device)
    opened += o
    peer_flags, o = _exchange(lib, flags, ranks, rank, sym_buffer.group, device)
    opened += o
    peer_ids, o = _exchange(lib, ids_all, ranks, rank, sym_buffer.group, device)
    opened += o
    state = State(lib, x_all, contrib, flags, ids_all, route_owner, peer_x,
                  peer_contrib, peer_flags, peer_ids, allocator, pools, opened,
                  xs_all=xs_all, peer_xs=peer_xs)
    sym_buffer._ipc_state = state
    return state


def destroy(state):
    if state is None:
        return
    for pointer in state.opened:
        try:
            state.lib.hcu_ipc_close(ctypes.c_void_p(pointer))
        except Exception:
            pass
    state.x_all = None
    state.xs_all = None
    state.peer_xs = None
    state.contrib = None
    state.flags = None
    state.ids_all = None
    state.route_owner = None
    state.peer_x = None
    state.peer_contrib = None
    state.peer_flags = None
    state.peer_ids = None
    state.pools.clear()
    state.opened.clear()