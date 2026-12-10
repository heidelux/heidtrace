#!/usr/bin/env bash
# Count CUDA launch calls of one command with bpftime host-side uprobes.
#
# Usage:
#   export BPFTIME_SRC=/path/to/bpftime        # source tree with a build/ directory
#   export CUDA_VISIBLE_DEVICES=1               # exactly one GPU
#   bash probes/launch-count/run.sh <output-dir> -- <command> [args...]
#
# On a shared machine, set HEIDTRACE_ALLOWED_GPUS (for example "1 2") so the
# script refuses any other GPU.
#
# For a wrapper script that starts the traced program itself (for example a
# script that starts a vLLM server), set TARGET_SETS_PRELOAD=1. The script then
# receives BPFTIME_PRELOAD and applies it only to the traced program.
#
# Output in <output-dir>:
#   probe.csv   pid,function,calls
#   probe.log   attach messages from the loader
#   target.log  output of the traced command
#
# This script only stops the probe process it started itself.

set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BPFTIME_SRC=${BPFTIME_SRC:-$HOME/bpftime}
BUILD=${BPFTIME_BUILD:-$BPFTIME_SRC/build}
LIBCUDA=${LIBCUDA:-$(readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1)}
LIBCUDART=${LIBCUDART:-}   # optional, for example the libcudart.so.12 used by PyTorch

[ $# -ge 3 ] && [ "$2" = "--" ] || { echo "usage: $0 <output-dir> -- <command> [args...]"; exit 2; }
OUT=$1
shift 2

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
for f in "$SERVER_SO" "$AGENT_SO" "$HERE/launch_count"; do
  [ -f "$f" ] || { echo "STOP: missing $f"; exit 2; }
done

mkdir -p "$OUT"

# A per-user shared-memory name so this run never touches another user's bpftime.
export BPFTIME_GLOBAL_SHM_NAME=bpftime_maps_shm_${USER}_launch_count
export BPFTIME_SHM_MEMORY_MB=${BPFTIME_SHM_MEMORY_MB:-256}
export SPDLOG_LEVEL=${SPDLOG_LEVEL:-warn}
export LD_LIBRARY_PATH="$BUILD/attach/text_segment_transformer${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Host-side uprobes do not need PTX. Without this switch the agent copies every
# CUDA fatbin it sees into /tmp/bpftime-fatbin-work.* (hard-coded, ignores
# TMPDIR) and tries to run cuobjdump on it. On a machine without cuobjdump
# the copies are never removed, and one vLLM session left about 200 GB.
export BPFTIME_CUDA_DISABLE_CUOBJDUMP=${BPFTIME_CUDA_DISABLE_CUOBJDUMP:-1}
tmp_before=$(find /tmp -maxdepth 1 -name 'bpftime-fatbin-work.*' -user "$USER" 2>/dev/null | wc -l)

LD_PRELOAD="$SERVER_SO" "$HERE/launch_count" "$LIBCUDA" $LIBCUDART \
  >"$OUT/probe.csv" 2>"$OUT/probe.log" &
probe_pid=$!

stop_probe() {
  if kill -0 "$probe_pid" 2>/dev/null; then
    kill -INT "$probe_pid"
    wait "$probe_pid" 2>/dev/null
  fi
}
trap stop_probe EXIT

for _ in $(seq 1 20); do
  grep -q '^ready:' "$OUT/probe.log" 2>/dev/null && break
  kill -0 "$probe_pid" 2>/dev/null || break
  sleep 0.5
done
if ! grep -q '^ready:' "$OUT/probe.log" 2>/dev/null; then
  echo "probe did not become ready:"
  cat "$OUT/probe.log"
  exit 1
fi
cat "$OUT/probe.log"

# libcuda is preloaded together with the agent. PyTorch normally opens
# libcuda later with dlopen; preloading makes sure the library is already
# mapped when the agent installs the uprobes.
export BPFTIME_PRELOAD="$AGENT_SO:$LIBCUDA"
if [ "${TARGET_SETS_PRELOAD:-0}" = "1" ]; then
  # The target script applies BPFTIME_PRELOAD only to the process it wants
  # traced. A shell with the agent loaded can hang when it forks.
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
echo "--- probe.csv"
cat "$OUT/probe.csv"
exit "$target_rc"
