#!/usr/bin/env bash
set -eo pipefail

stage=${1:-}
if [[ "$stage" != test && "$stage" != bench ]]; then
    echo 'Usage: bash scripts/run_hcu.sh {test|bench} [--shared] [--w4a4|--w4a8] [--eco] [--backend deepgemm|native] [ARGS...]' >&2
    exit 2
fi
shift
suffix=
precision=_w4a8
eco=
backend=${GC_MOE_HCU_BACKEND:-deepgemm}
while true; do
    case "${1:-}" in
        --shared) suffix=_se ;;
        --w4a4) precision=_w4a4 ;;
        --w4a8) precision=_w4a8 ;;
        --eco) eco=1 ;;
        --backend) backend=${2:?set --backend deepgemm or native}; shift 2; continue ;;
        --native) backend=native ;;
        --deepgemm) backend=deepgemm ;;
        *) break ;;
    esac
    shift
done
if [[ -n "$eco" ]]; then
    if [[ "$stage" != test ]]; then
        echo '--eco selects the fused-EPLB accuracy test; no benchmark entry' >&2
        exit 2
    fi
    entry=tests/hcu/test_hcu${precision}_gc_eco_moe.py
else
    case "$stage" in
        test) entry=tests/hcu/test_hcu${precision}_gc_moe${suffix}.py ;;
        bench) entry=benchmarks/hcu/benchmark_hcu${precision}_gc_moe${suffix}.py ;;
    esac
fi

if [[ -f /opt/dtk/env.sh && -z "${DTKROOT:-}" ]]; then
    # DTK's env.sh references optional variables without defaults.
    source /opt/dtk/env.sh
fi
if [[ -d /opt/mpi/lib ]]; then
    export LD_LIBRARY_PATH="/opt/mpi/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export GC_MOE_HCU_BACKEND="$backend"
export DEEPEP_DISABLE_NETWORK=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
if [[ -n "${GC_MOE_HCU_DEEPGEMM:-}" ]]; then
    export PYTHONPATH="${GC_MOE_HCU_DEEPGEMM}${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [[ ${GC_MOE_NUM_NODES:-1} == 1 ]]; then
    rendezvous=(--standalone)
else
    rendezvous=(--nnodes="$GC_MOE_NUM_NODES" --node-rank="${GC_MOE_NODE_RANK:?set the HCU node rank}"
                --master-addr="${MASTER_ADDR:?set the HCU rendezvous address}"
                --master-port="${MASTER_PORT:-29500}")
fi
cd "$(dirname "$0")/.."
exec "${GC_MOE_PYTHON_BIN:-python}" -m torch.distributed.run \
    "${rendezvous[@]}" --nproc-per-node="${GC_MOE_NUM_HCUS:-8}" "$entry" "$@"