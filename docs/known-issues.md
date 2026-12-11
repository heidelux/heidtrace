# Known issues

All issues were found with bpftime `cf91dcd` on a Tesla T4 with PyTorch
2.8.0+cu128 and vLLM 0.11.0.

## 1. `import torch` is about 80 times slower under the bpftime agent

With the bpftime agent preloaded, vLLM needs about 330 s to become ready in
CUDA Graph mode instead of under 43 s. Model loading, `torch.compile`, and
graph capture take the same time as without the agent. The extra time is
spent before vLLM prints anything in each process.

`heidtrace startup` shows where it goes. Run it under
`TARGET_SETS_PRELOAD=1 bash scripts/run.sh launch-count <dir> --` to get both
columns in one run. A run on 2026-12-11 gave 113.3 s and the same 393 lines.

| Step | No agent | Agent preloaded |
|---|---|---|
| `import torch` | 1.3 s | 107.2 s |
| first CUDA tensor | 0.4 s | 0.1 s |
| `import vllm` | 0.7 s | 0.7 s |

During the slow import the agent prints
`VM factory for name: llvm already registered, overwriting` 393 times, about
one line every 0.27 s.

What has been ruled out so far:

- `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` does not change the time, so the fatbin
  copies in issue 2 are not the cause.
- `BPFTIME_VM_NAME=ubpf` does not change the time (108.2 s, still 393 lines).
- `LD_DEBUG=files` shows that the agent library is initialised only once in
  the Python process.
- The import starts no subprocesses.

Suspect: the agent wraps `dlopen` and calls
`bpf_attach_ctx::attach_uninstantiated_handlers()` after each new library
while uprobes are still pending (`runtime/agent/agent.cpp`). Importing torch
loads many libraries.

Workaround for now: fill the Triton and torch compile caches without the
agent, and accept the slow start-up. Steady-state serving is not affected in
the runs so far, but overhead has not been measured yet.

## 2. CUDA attach leaves fatbin copies in `/tmp`

When CUDA attach is enabled, the agent writes every registered CUDA fatbin to
a new `/tmp/bpftime-fatbin-work.XXXXXX` directory and runs `cuobjdump` on it.
The path is hard-coded and ignores `TMPDIR`. When `cuobjdump` is missing, the
function returns early and the directory is never removed. One vLLM session
left about 200 GB in `/tmp`.

Host-side uprobes do not need PTX, so `scripts/run.sh` sets
`BPFTIME_CUDA_DISABLE_CUOBJDUMP=1`, which skips the copy entirely.

## 3. uprobes on the system libc never fire under the agent

The first version of the T1 probe attached to `accept4`, `write`, `send`,
`close`, and related calls in `/usr/lib/x86_64-linux-gnu/libc.so.6`. All
attachments succeeded, but no event was ever recorded, not even from a small
Python TCP server that calls `accept` and `write` directly. The libcuda
uprobes in the same run worked. The bpftime `example/malloc` program, which
probes `malloc` in `libc.so.6`, also counted nothing on this machine.

Workaround: the vLLM API server runs on uvloop, which carries its own copy of
libuv with exported symbols. `host-events` probes `uv_accept`,
`uv_tcp_getpeername`, and `uv_close` there. Small writes in uvloop go straight
to `write(2)` without passing through a libuv write call, so the data sends
are taken from uvloop's `UVStream.write` (the Cython wrapper behind
`transport.write`), keyed by the stream object that `uv_accept` stores in the
handle. This ties the probe to the uvloop build, and the symbol name has to be
checked when uvloop changes.

Not yet understood: why the libc hooks do not trigger. It may be that the
agent skips or cannot patch libc because it depends on libc itself.
