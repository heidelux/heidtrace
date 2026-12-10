# heidtrace

Request-level GPU tracing for LLM inference servers with eBPF.

heidtrace observes an inference server such as vLLM from the outside, without
changing its code. Host-side probes run in user space through
[bpftime](https://github.com/eunomia-bpf/bpftime) on the CUDA libraries. The
goal is to connect GPU work (kernel launches, CUDA Graph replays, and later
the work inside an attention kernel) to the requests that it serves.

> Status: early research code from an undergraduate thesis at Institut
> Teknologi Bandung. Only the launch-count probe exists so far.

## What works

| Part | Status |
|---|---|
| `probes/launch-count` | Counts `cuLaunchKernel`, `cuLaunchKernelEx`, `cuGraphLaunch`, and their `_ptsz` variants per process. Matches CUPTI exactly on a PyTorch micro workload, and runs through full vLLM 0.11.0 sessions in CUDA Graph and eager modes. |
| `workloads/launch_mix.py` | Known mix of eager launches and CUDA Graph replays, with an optional CUPTI reference. |
| `tools/startup_split.py` | Times `import torch`, the first CUDA tensor, and `import vllm` separately, to see where an agent slows start-up. |

Planned next: event timestamps and serving-phase markers, then batch
membership from token send times, then an eGPU probe on one attention kernel.

## Tested setup

- NVIDIA Tesla T4 (compute capability 7.5), driver 595.112.07
- bpftime commit `cf91dcd` built with CUDA attach and the LLVM JIT
- PyTorch 2.8.0+cu128, vLLM 0.11.0 with the Triton attention backend
- Qwen2.5-1.5B-Instruct in FP16

## Quick start

Build bpftime with CUDA attach enabled first (see the bpftime README).

```bash
export BPFTIME_SRC=/path/to/bpftime
make -C probes/launch-count BPFTIME_SRC=$BPFTIME_SRC

export CUDA_VISIBLE_DEVICES=1
bash probes/launch-count/run.sh out/a -- python workloads/launch_mix.py --eager 100 --replays 50
bash probes/launch-count/run.sh out/b -- python workloads/launch_mix.py --eager 200 --replays 100
```

The difference between run `b` and run `a` should be +100 kernel launches
and +50 graph launches. Compare with CUPTI:

```bash
python workloads/launch_mix.py --eager 100 --replays 50 --cupti
```

Each run writes `probe.csv`, `probe.log`, and `target.log` to the output
directory.

## Using it on a shared machine

- Set `HEIDTRACE_ALLOWED_GPUS` (for example `"1 2"`). `run.sh` then refuses
  any other GPU.
- The bpftime shared-memory name contains your user name, so runs never touch
  another user's bpftime state.
- `run.sh` sets `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` and warns if new
  `/tmp/bpftime-fatbin-work.*` directories appear. See
  [docs/known-issues.md](docs/known-issues.md).
- No step needs root.

## Known issues

See [docs/known-issues.md](docs/known-issues.md). The most important one is
that `import torch` becomes about 80 times slower when the bpftime agent is
preloaded, which makes vLLM start-up take several minutes.
