# gpu-kernels (device probe prototype)

This probe runs eBPF inside the GPU. bpftime takes the PTX of a kernel when it
loads, patches the eBPF program in, and recompiles it for the GPU (the eGPU
path of bpftime CUDA attach).

The prototype attaches to the three Triton kernels that vLLM 0.11 runs for
attention and the KV cache, and counts how many GPU threads finish each one:

| Point | Kernel |
|---|---|
| G1 | `kernel_unified_attention_2d`, `kernel_unified_attention_3d` |
| G2 | `reshape_and_cache_kernel_flash` |

It has been run on a Tesla T4 with vLLM in eager mode, in one process
(`VLLM_ENABLE_V1_MULTIPROCESSING=0`). The probes fire in all three kernels and
the model output stays the same as without the probe.

Next steps are per-block timing, the sequence each block works on (read from
the kernel arguments), CUDA Graph mode, and `vllm serve`.

## What it needs

- bpftime with [`patches/bpftime-cuLaunchKernelEx.patch`](../../patches/bpftime-cuLaunchKernelEx.patch).
  Triton launches its kernels with `cuLaunchKernelEx`, which stock bpftime
  does not hook yet.
- The PTX of the Triton kernels. Fill the Triton cache once without the
  agent, then point `BPFTIME_CUDA_LATE_PTX_DIR` at the PTX files. Each kernel
  name must have exactly one PTX file there.
- GPU programs must be named `cuda__*`, otherwise bpftime skips them.

Build the probe, then run it under `scripts/run.sh` like the host probes. The
loader prints the summed per-thread counters once per second to `probe.out`:

```bash
make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/triton/cache
bash scripts/run.sh gpu-kernels out/gpu -- vllm serve ...
```

`run.sh` requires `BPFTIME_CUDA_LATE_PTX_DIR`, unloads
`BPFTIME_CUDA_DISABLE_CUOBJDUMP`, and preloads only the agent (no `libcuda`),
so the agent lives in exactly one process. The target must run single-process
(`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
