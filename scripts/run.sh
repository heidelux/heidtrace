#!/usr/bin/env bash
# Run one command under a heidtrace probe.
#
# Usage:
#   export BPFTIME_SRC=/path/to/bpftime        # source tree with a build/ directory
#   export CUDA_VISIBLE_DEVICES=1               # exactly one GPU
#   bash scripts/run.sh <probe> <output-dir> -- <command> [args...]
#
# <probe> is a directory under probes/ (launch-count, host-events, or
# gpu-kernels). gpu-kernels needs BPFTIME_CUDA_LATE_PTX_DIR set to the Triton
# PTX cache (one variant per kernel name).
#
# On a shared machine, set HEIDTRACE_ALLOWED_GPUS (for example "1 2") so the
# script refuses any other GPU.
#
# For a wrapper that starts the traced program itself (for example
# heidtrace session, which starts vLLM), set TARGET_SETS_PRELOAD=1.
# The wrapper then receives BPFTIME_PRELOAD and applies it only to the
# program it wants traced. A shell with the agent loaded can hang on fork.
#
# Output in <output-dir>:
#   probe.out   what the loader prints (counts or events, see the probe README)
#   probe.log   attach messages from the loader
#   gpu.csv     NVML device counters on the trace clock (when heidtrace is on PATH)
#   target.log  output of the traced command
#
# This script only stops the probe process it started itself.

set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BPFTIME_SRC=${BPFTIME_SRC:-$HOME/bpftime}
BUILD=${BPFTIME_BUILD:-$BPFTIME_SRC/build}
LIBCUDA=${LIBCUDA:-$(readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1)}
LIBCUDART=${LIBCUDART:-}   # optional for launch-count, for example the libcudart.so.12 used by PyTorch

[ $# -ge 4 ] && [ "$3" = "--" ] || { echo "usage: $0 <probe> <output-dir> -- <command> [args...]"; exit 2; }
PROBE=$1
OUT=$2
shift 3

case "$PROBE" in
  launch-count) LOADER=$ROOT/probes/launch-count/launch_count; LOADER_ARGS=("$LIBCUDA" ${LIBCUDART:+"$LIBCUDART"}) ;;
  host-events)
    LOADER=$ROOT/probes/host-events/host_events
    # The libuv copy inside uvloop, used by the vLLM API server (T1). It is
    # looked up in the active virtualenv or conda/micromamba environment.
    if [ -z "${UVLOOP_SO:-}" ]; then
      for so in "${VIRTUAL_ENV:-${CONDA_PREFIX:-/nonexistent}}"/lib/python3*/site-packages/uvloop/loop*.so; do
        [ -e "$so" ] && { UVLOOP_SO=$(readlink -f "$so"); break; }
      done
    fi
    [ -n "${UVLOOP_SO:-}" ] || echo "warning: uvloop not found in the active environment, T1 is not traced (set UVLOOP_SO)"
    LOADER_ARGS=("$LIBCUDA" "${UVLOOP_SO:-}") ;;
  gpu-kernels) LOADER=$ROOT/probes/gpu-kernels/gpu_kernels; LOADER_ARGS=(); DEVICE_PROBE=1 ;;
  *) echo "STOP: unknown probe '$PROBE' (launch-count, host-events, or gpu-kernels)"; exit 2 ;;
esac

case "${CUDA_VISIBLE_DEVICES:-}" in
  ''|*,*) echo "STOP: set CUDA_VISIBLE_DEVICES to exactly one GPU"; exit 2 ;;
esac
if [ -n "${HEIDTRACE_ALLOWED_GPUS:-}" ]; then
  case " $HEIDTRACE_ALLOWED_GPUS " in
    *" $CUDA_VISIBLE_DEVICES "*) ;;
    *) echo "STOP: GPU $CUDA_VISIBLE_DEVICES is not in HEIDTRACE_ALLOWED_GPUS ($HEIDTRACE_ALLOWED_GPUS)"; exit 2 ;;
  esac
fi

SERVER_SO=$BUILD/runtime/syscall-server/libbpftime-syscall-server.so
AGENT_SO=$BUILD/runtime/agent/libbpftime-agent.so
for f in "$SERVER_SO" "$AGENT_SO" "$LOADER"; do
  [ -f "$f" ] || { echo "STOP: missing $f (build bpftime and run make in probes/$PROBE)"; exit 2; }
done

mkdir -p "$OUT"

# A per-user shared-memory name so this run never touches another user's bpftime.
export BPFTIME_GLOBAL_SHM_NAME=bpftime_maps_shm_${USER}_${PROBE//-/_}
export BPFTIME_SHM_MEMORY_MB=${BPFTIME_SHM_MEMORY_MB:-256}
export SPDLOG_LEVEL=${SPDLOG_LEVEL:-warn}
export LD_LIBRARY_PATH="$BUILD/attach/text_segment_transformer${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Host-side uprobes do not need PTX. Without this switch the agent copies every
# CUDA fatbin it sees into /tmp/bpftime-fatbin-work.* (hard-coded, ignores
# TMPDIR) and tries to run cuobjdump on it. On a machine without cuobjdump
# the copies are never removed, and one vLLM session left about 200 GB.
# Device probes are the opposite: they need the PTX to patch into the kernels,
# so they point at the Triton PTX cache instead (which also keeps the agent out
# of /tmp).
if [ "${DEVICE_PROBE:-0}" = "1" ]; then
  [ -n "${BPFTIME_CUDA_LATE_PTX_DIR:-}" ] || { echo "STOP: gpu-kernels needs BPFTIME_CUDA_LATE_PTX_DIR (Triton PTX cache, one variant per kernel name)"; exit 2; }
  unset BPFTIME_CUDA_DISABLE_CUOBJDUMP
else
  export BPFTIME_CUDA_DISABLE_CUOBJDUMP=${BPFTIME_CUDA_DISABLE_CUOBJDUMP:-1}
fi
tmp_before=$(find /tmp -maxdepth 1 -name 'bpftime-fatbin-work.*' -user "$USER" 2>/dev/null | wc -l)

LD_PRELOAD="$SERVER_SO" "$LOADER" "${LOADER_ARGS[@]}" >"$OUT/probe.out" 2>"$OUT/probe.log" &
probe_pid=$!

# Device counters (NVML) on the trace clock, read by heidtrace top. Only this
# script's own recorder is stopped. HEIDTRACE_GPU_CSV=0 turns it off.
gpu_pid=
if [ "${HEIDTRACE_GPU_CSV:-1}" = 1 ] && command -v heidtrace >/dev/null; then
  heidtrace gpu --csv "$OUT/gpu.csv" --quiet --interval "${HEIDTRACE_GPU_INTERVAL:-0.2}" \
    >"$OUT/gpu.log" 2>&1 &
  gpu_pid=$!
fi

stop_probe() {
  if kill -0 "$probe_pid" 2>/dev/null; then
    kill -INT "$probe_pid"
    wait "$probe_pid" 2>/dev/null
  fi
  if [ -n "$gpu_pid" ] && kill -0 "$gpu_pid" 2>/dev/null; then
    kill -INT "$gpu_pid"
    wait "$gpu_pid" 2>/dev/null
  fi
}
trap stop_probe EXIT

for _ in $(seq 1 40); do
  grep -q '^ready:' "$OUT/probe.log" 2>/dev/null && break
  kill -0 "$probe_pid" 2>/dev/null || break
  sleep 0.5
done
if ! grep -q '^ready:' "$OUT/probe.log" 2>/dev/null; then
  echo "probe did not become ready:"
  cat "$OUT/probe.log"
  exit 1
fi
grep -E '^(ready|skip)' "$OUT/probe.log"
if [ "$PROBE" != launch-count ]; then
  if command -v heidtrace >/dev/null; then
    echo "live view: heidtrace top $OUT/probe.out"
  else
    echo "live view: build the CLI with scripts/build-cli.sh, then run heidtrace top $OUT/probe.out"
  fi
fi

# For host probes, libcuda is preloaded together with the agent: PyTorch opens
# libcuda later with dlopen, and preloading makes sure it is already mapped
# when the agent installs the uprobes. Device probes load their kernels with
# cuModuleLoadData through BPFTIME_CUDA_LATE_PTX_DIR, so they need only the
# agent, and it must live in exactly one process (set
# VLLM_ENABLE_V1_MULTIPROCESSING=0 on the target).
if [ "${DEVICE_PROBE:-0}" = "1" ]; then
  export BPFTIME_PRELOAD="$AGENT_SO"
else
  export BPFTIME_PRELOAD="$AGENT_SO:$LIBCUDA"
fi
if [ "${TARGET_SETS_PRELOAD:-0}" = "1" ]; then
  "$@" >"$OUT/target.log" 2>&1
else
  LD_PRELOAD="$BPFTIME_PRELOAD" "$@" >"$OUT/target.log" 2>&1
fi
target_rc=$?

stop_probe
trap - EXIT

echo "target exit code: $target_rc"
tmp_after=$(find /tmp -maxdepth 1 -name 'bpftime-fatbin-work.*' -user "$USER" 2>/dev/null | wc -l)
if [ "$tmp_after" -gt "$tmp_before" ]; then
  echo "WARNING: $((tmp_after - tmp_before)) new /tmp/bpftime-fatbin-work.* directories; remove them"
fi
if ls /dev/shm 2>/dev/null | grep -q "^${BPFTIME_GLOBAL_SHM_NAME}$"; then
  echo "WARNING: /dev/shm/$BPFTIME_GLOBAL_SHM_NAME is still there"
fi
exit "$target_rc"
