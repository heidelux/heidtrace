# Running heidtrace on your GPU

Three levels, all as a normal user (no root, no driver or CUDA changes).
Level 1 takes minutes and is already a useful result.

## Level 1: map the kernels (no bpftime)

Run your inference server once so the Triton cache is filled, then in the same
Python environment:

```bash
heidtrace profile new <gpu> --collect --python /path/to/venv/bin/python
heidtrace profile kernels <gpu>          # do the baseline kernels have PTX here?
```

This writes `gpus/<gpu>/` with `gpu.toml`, `kernel-map.md`, and `doctor.md`.
Send it as a pull request, or paste both reports into a
[GPU report](https://github.com/heidelux/heidtrace/issues/new?template=new-result.yml).
Names: lowercase, digits, `-` (`a100-80gb`, `h100-sxm`, `rtx-4090`).

## Level 2: host probes

bpftime built user-locally with CUDA attach and the LLVM JIT, then:

```bash
make -C probes/host-events BPFTIME_SRC=$BPFTIME_SRC
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/graph -- \
    heidtrace session --profile <gpu> --out out/graph/session --mode graph
heidtrace timeline out/graph
```

Send `out/graph/analysis/report.md`. Start-up is slow under the agent
([known issue 1](known-issues.md)).

## Level 3: device probes

1. Apply [`patches/bpftime-cuLaunchKernelEx.patch`](../patches/bpftime-cuLaunchKernelEx.patch)
   and rebuild bpftime.
2. Put the Triton PTX in one directory, one file per kernel name.
3. If your GPU runs other kernels, set `[device_probes] kernels` in
   `gpus/<gpu>/gpu.toml`, then:

```bash
heidtrace profile kernels <gpu> --write
make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/ptx
VLLM_ENABLE_V1_MULTIPROCESSING=0 bash scripts/run.sh gpu-kernels out/g1 -- \
    python your_offline_script.py --enforce-eager
heidtrace top out/g1/probe.out --summary > summary.txt
```

Send `summary.txt`, `probe.out` (small), and whether the greedy output matched
a run without the probe. Set `HEIDTRACE_SM_COUNT` if the SM count is wrong.

Never send model weights, large traces, host names, user names, or
credentials. A failure is a result too: open an issue with `heidtrace doctor`.
