# gpu-kernels (device probe, G1 and G2)

This probe runs eBPF inside the GPU. bpftime takes the PTX of a kernel when it
loads, patches the eBPF programs in, and compiles the result for the GPU (the
eGPU path of bpftime CUDA attach).

It attaches to the Triton kernels that vLLM 0.11 runs for attention and the
KV cache:

| Point | Kernel | Name in the view |
|---|---|---|
| G1 | `kernel_unified_attention_2d` | `attn2d` |
| G1 | `kernel_unified_attention_3d` | `attn3d` |
| G2 | `reshape_and_cache_kernel_flash` | `cache` |

## What it records (v2)

Thread (0,0,0) of every thread block records, on entry and exit:

- the block's start and end on `%globaltimer`, giving its duration;
- the SM it ran on (`%smid`);
- for block 0, that a launch started.

The maps hold, per kernel: launches, finished blocks, the sum of block
durations, a log2 histogram of block durations (40 buckets), blocks per SM
(up to 256 SMs), and the `%globaltimer` of the latest launch and block exit.

All maps are bpftime GPU array maps (`BPF_MAP_TYPE_GPU_ARRAY_MAP`), one copy in
device memory updated with atomic adds. Their size does not depend on the
grid. Version 1 used per-thread maps, which hold one slot per GPU thread
(`BPFTIME_MAP_GPU_THREAD_COUNT`, 1024 in that run). The attention kernels
have far more threads than that. In bpftime `cf91dcd` a thread whose global id
is past the last slot prints a warning from the GPU and still gets an address
past the end of the map (`array_map_offset` in the trampoline), so v1 counted
only the first 1024 threads and may have written outside its map.

The block duration is from the entry to the exit of thread 0. Triton runs the
threads of a block in step through barriers, so it is close to the block's
time, but it is not the time of the slowest warp.

**Status:** v2 compiles to BPF and its output is read by `heidtrace top`. It
has not run on a GPU yet. v1 (thread exit counts) ran inside all three kernels
on a Tesla T4 with unchanged model output.

## Output

The loader prints `gk-format 2`, then once per second (`--interval`) one line
per kernel with cumulative counters:

```text
gk mono=<ns> real=<ns> k=attn3d launches=<n> blocks=<n> busy_ns=<n> skipped=<n> launch_gt=<ns> end_gt=<ns> hist=<bucket>:<n>,... sm=<sm>:<n>,...
```

`mono` and `real` are the host `CLOCK_MONOTONIC` and `CLOCK_REALTIME` when the
maps were read. `launch_gt` and `end_gt` are GPU `%globaltimer` values.
`skipped` counts block exits without a usable start time. `hist` bucket `b`
counts blocks that took from 2^b to 2^(b+1) ns. `heidtrace top probe.out`
turns the counters into rates (see the README, "What you see").

## What it needs

- bpftime with [`patches/bpftime-cuLaunchKernelEx.patch`](../../patches/bpftime-cuLaunchKernelEx.patch).
  Triton launches its kernels with `cuLaunchKernelEx`, which stock bpftime
  does not hook yet. `heidtrace doctor` shows whether the hook is in.
- The PTX of the Triton kernels. Fill the Triton cache once without the
  agent, then point `BPFTIME_CUDA_LATE_PTX_DIR` at the PTX files. Each kernel
  name must have exactly one PTX file there.
- GPU programs must be named `cuda__*`, otherwise bpftime skips them.
- The target must run in one process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`,
  offline `LLM`). `run.sh` preloads only the agent into it.

```bash
make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/triton/ptx
VLLM_ENABLE_V1_MULTIPROCESSING=0 bash scripts/run.sh gpu-kernels out/g1 -- python offline.py
heidtrace top out/g1/probe.out
```

## Adding a kernel

1. Check with `heidtrace kernel-map --grep <name>` that the kernel has PTX for
   your GPU.
2. Add an id and a name in `gpu_kernels.h` (`K_*`, `N_KERNELS`,
   `KERNEL_NAMES`).
3. Add one `PROBE(name, "<kernel symbol>", K_ID)` line in `gpu_kernels.bpf.c`.
4. Add the name and its G point to `describe()` in `cli/src/devprobe.rs`.
