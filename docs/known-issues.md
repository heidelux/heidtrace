# Known issues

Both issues were found with bpftime `cf91dcd` on a Tesla T4 with PyTorch
2.8.0+cu128 and vLLM 0.11.0.

## 1. `import torch` is about 80 times slower under the bpftime agent

With the bpftime agent preloaded, vLLM needs about 330 s to become ready in
CUDA Graph mode instead of under 43 s. Model loading, `torch.compile`, and
graph capture take the same time as without the agent. The extra time is
spent before vLLM prints anything in each process.

`tools/startup_split.py` shows where it goes.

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

Host-side uprobes do not need PTX, so `probes/launch-count/run.sh` sets
`BPFTIME_CUDA_DISABLE_CUOBJDUMP=1`, which skips the copy entirely.
