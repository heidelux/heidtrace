# gpu-kernels (device probe)

eBPF inside the GPU. bpftime patches these programs into the PTX of each
kernel in [`kernels.def`](kernels.def) when it loads (the eGPU path of bpftime
CUDA attach). The list comes from the GPU profile:

```bash
heidtrace profile kernels tesla-t4 --write    # gpus/<gpu> -> kernels.def
make BPFTIME_SRC=$BPFTIME_SRC
```

Thread (0,0,0) of every block records its start, end, and SM. Block 0 also
records the grid and block size. Per kernel the GPU maps hold:

| Counter | Meaning |
|---|---|
| launches, grid, threads | launches, and blocks and threads per block of the last one |
| kernel time (`spans`, `span_ns`, `khist`) | block 0 entry to the exit of the launch's last block |
| block time (`busy_ns`, `hist`) | sum and log2 histogram of block durations |
| `sm` | finished blocks per SM |
| `skipped` | block exits without a usable start |
| `launch_gt`, `end_gt` | `%globaltimer` of the last launch and block exit |

The last block of a launch is the one that brings the finished-block count up
to the sum of launched grids, which needs launches of one kernel not to
overlap (true on one stream). All maps are GPU array maps updated with atomic
adds, so their size does not depend on the grid.

## Output

```text
gk-format 3
gk-kernel k=attn3d point=G1 name=kernel_unified_attention_3d
gk mono=<ns> real=<ns> k=attn3d launches= blocks= busy_ns= skipped= launch_gt= end_gt= spans= span_ns= grid= threads= hist=b:n,... khist=b:n,... sm=id:n,...
```

Counters are cumulative; `heidtrace top probe.out` turns them into rates, and
`heidtrace top probe.out --summary` prints the totals.

## Needs

- bpftime with [`patches/bpftime-cuLaunchKernelEx.patch`](../../patches/bpftime-cuLaunchKernelEx.patch)
  (Triton launches with `cuLaunchKernelEx`).
- `BPFTIME_CUDA_LATE_PTX_DIR`: the Triton PTX, one file per kernel name, from
  a cache filled by one run without the agent.
- One target process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, offline `LLM`).
