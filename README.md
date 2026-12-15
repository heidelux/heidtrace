<div align="center">

# heidtrace

**eBPF inside the GPU kernels of an LLM inference server.**

[![ci](https://github.com/heidelux/heidtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/heidelux/heidtrace/actions/workflows/ci.yml)
![eBPF](https://img.shields.io/badge/eBPF-bpftime%20%2F%20eGPU-orange)
![vLLM](https://img.shields.io/badge/vLLM-0.11-blue)
![Rust](https://img.shields.io/badge/CLI-Rust-B7410E)
![Status](https://img.shields.io/badge/status-research%20prototype-lightgrey)

<img src="docs/img/demo.gif" alt="heidtrace chat sending prompts to vLLM next to heidtrace top tracing the same run" width="900">

</div>

heidtrace patches small eBPF programs into the GPU kernels that serve your
model (through [bpftime](https://github.com/eunomia-bpf/bpftime) eGPU), follows
launches, copies, and streamed tokens on the host, and puts both on one clock.
No server changes, no model rebuild, no root.

| | inside the kernel | sees requests | own code in the kernel |
|---|:-:|:-:|:-:|
| Nsight, CUPTI | counters | no | no |
| NVBit | yes | no | yes |
| request metrics | no | yes | no |
| **heidtrace** | **yes** | **yes** | **yes (eBPF)** |

As far as we know no other tool joins in-kernel GPU probes with requests. If
you know one, tell us.

## Quick start (any NVIDIA GPU, no probes)

```bash
bash scripts/build-cli.sh
heidtrace gpu                          # live device counters
heidtrace kernel-map --grep attention  # which kernels can carry a device probe here
heidtrace doctor                       # is this machine ready for the probes
```

## Trace the GPU

```bash
export BPFTIME_SRC=/path/to/bpftime CUDA_VISIBLE_DEVICES=1
heidtrace profile kernels tesla-t4 --write     # kernels to probe, from gpus/<gpu>
make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/triton/ptx
VLLM_ENABLE_V1_MULTIPROCESSING=0 bash scripts/run.sh gpu-kernels out/g1 -- python offline.py
heidtrace top out/g1/probe.out                 # live kernel view
heidtrace top out/g1/probe.out --summary       # totals of every kernel
```

Per kernel the view shows launches, grid and threads per block, kernel time
(avg, p50, p99), block time (p50, p99, share), SMs used, and skipped blocks;
the selected kernel gets both duration histograms and its SM spread.

| Key | | Option |
|---|---|---|
| `/` | search by name, point, or kernel (`G2`, `attention 3d`) | `--grep TEXT` |
| `s` | sort: block time, kernel time, kernel p99, launches, block p99 | `--sort KEY` |
| up, down | select a kernel for the detail | |
| `t` | rates over the window, or totals since start | `--total` |
| `a` | detail of every listed kernel | |
| `p`, `+`, `-` | pause and replay speed | `--replay --speed X` |

Host probes (T1 to T5: tokens, launches, graphs, syncs, copies) work the same
way with `probes/host-events`, `heidtrace session`, and `heidtrace timeline`.
Observation points are in [docs/probes.md](docs/probes.md).

## Status

| | |
|---|---|
| Host probes T1 to T5 | **works** on a T4, eager and CUDA Graph mode |
| Device probe: block time, SM, launches (G1, G2) | **ran** on a T4, eager, output unchanged ([result](gpus/tesla-t4/results/2026-12-15-device-v2.md)) |
| Device probe: kernel time, grid, threads, `reduce_segments` | **ran** on a T4, all 4 Triton kernels, every launch timed, output unchanged ([result](gpus/tesla-t4/results/2026-12-15-device-v3.md)) |
| Per-request GPU time | in progress: block to sequence from kernel arguments |
| CUDA Graph mode, `vllm serve` for device probes | not yet: one process only |

On a T4 only the Triton kernels vLLM runs carry usable PTX
([kernel map](gpus/tesla-t4/kernel-map.md)); newer GPUs may differ.

## GPUs

| GPU | arch | kernel map | host probes | device probes | profile |
|---|---|---|---|---|---|
| Tesla T4 | sm_75 | done | eager, graph | v3, eager | [tesla-t4](gpus/tesla-t4) |

Wanted: sm_80 (A100), sm_86 (A10, RTX 3090), sm_89 (L4, RTX 4090), sm_90
(H100), sm_100/120 (B200, RTX 5090). `heidtrace profile new <gpu> --collect`
starts one in minutes; see [gpus/](gpus/README.md) and
[docs/contributing-a-gpu.md](docs/contributing-a-gpu.md). Roles we are
looking for are in [CONTRIBUTING.md](CONTRIBUTING.md#who-we-are-looking-for).

## Commands

| Command | Does |
|---|---|
| `gpu` | device counters from NVML (`--once`, `--csv`) |
| `kernel-map` | which kernels of the stack carry PTX for this GPU |
| `doctor` | checks GPU, bpftime, patch, Python stack, leftovers |
| `profile` | `list`, `show`, `new`, `kernels` for the GPU profiles |
| `top` | live or `--replay` view of a trace; `--summary` for device traces |
| `timeline` | per-step and per-request tables of a host trace |
| `session`, `serve`, `chat` | start vLLM and drive it |
| `launch-mix`, `startup` | probe checks and agent start-up timing |

## Shared servers

`run.sh` takes exactly one GPU from `HEIDTRACE_ALLOWED_GPUS`, names bpftime
shared memory after the user, and warns about leftovers in `/tmp` and
`/dev/shm`. `session` and `serve` stop only their own process group.

## License

Probes in `probes/` are GPL-2.0, everything else MIT or Apache-2.0. See
[LICENSE](LICENSE). Known issues: [docs/known-issues.md](docs/known-issues.md).
