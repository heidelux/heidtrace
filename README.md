<div align="center">

# heidtrace

**eBPF inside the GPU kernels of an LLM inference server.**

heidtrace patches small eBPF programs into the GPU kernels that serve your
model, follows every launch, copy, and streamed token on the host, and puts
both on one clock. No changes to the server, no rebuild of the model, no root.

[![ci](https://github.com/heidelux/heidtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/heidelux/heidtrace/actions/workflows/ci.yml)
![eBPF](https://img.shields.io/badge/eBPF-bpftime%20%2F%20eGPU-orange)
![CUDA](https://img.shields.io/badge/CUDA-driver%20API-76B900)
![vLLM](https://img.shields.io/badge/vLLM-0.11-blue)
![Rust](https://img.shields.io/badge/CLI-Rust-B7410E)
![Status](https://img.shields.io/badge/status-research%20prototype-lightgrey)

<img src="docs/img/demo.gif" alt="heidtrace chat sending prompts to vLLM next to heidtrace top tracing the same run" width="900">

<sub>Host view: `heidtrace chat` sends prompts to Qwen2.5-1.5B-Instruct on vLLM 0.11 (Tesla T4) while `heidtrace top` traces the same run.</sub>

</div>

## Why

During inference the GPU runs a few kernels thousands of times per second:
attention, the KV cache write, GEMMs, sampling. Each launch serves a whole
batch of requests. GPU profilers see the kernels but not the requests.
Request metrics see the latency but not the kernels. And neither can run
your own code inside a kernel while it serves traffic.

heidtrace takes the GPU side first:

- **device probes** (G points) are eBPF programs that
  [bpftime](https://github.com/eunomia-bpf/bpftime) compiles to PTX and
  patches into a kernel when it loads (its eGPU path). They record what each
  thread block did: when it started and ended, on which SM, and for which
  sequence;
- **host probes** (T points) are eBPF uprobes in the server process. They
  give the context: engine steps, batch membership, and the tokens each
  client receives.

| | inside the kernel | sees requests | own code in the kernel | no server changes |
|---|:-:|:-:|:-:|:-:|
| GPU profilers (Nsight, CUPTI) | counters | no | no | yes |
| binary instrumentation (NVBit) | yes | no | yes | yes |
| request metrics, APM | no | yes | no | needs an SDK |
| **heidtrace** | **yes** | **yes** | **yes (eBPF)** | **yes** |

As far as we know, no other tool joins in-kernel GPU probes with request
identity. If you know one, please tell us.

## Try it on your GPU in two minutes

Three commands need nothing but an NVIDIA driver: no bpftime, no probes, no
root. They are also the most useful thing you can send us from a GPU we have
not seen (see [Help wanted](#help-wanted)).

```bash
bash scripts/build-cli.sh                    # one binary, needs only glibc

heidtrace gpu                                # live device counters
heidtrace kernel-map --markdown map.md       # which kernels can carry a device probe here
heidtrace doctor --markdown doctor.md        # is this machine ready for the probes
```

`heidtrace gpu --once` on a laptop:

```text
DEVICES  static, from NVML
+-----+------------------------------------+-------+---------+---------+------------+-----------+-----------+
| gpu | name                               | arch  |  memory |     bus | SM max MHz | power cap | PCIe link |
+-----+------------------------------------+-------+---------+---------+------------+-----------+-----------+
|   0 | NVIDIA GeForce RTX 3050 Laptop GPU | sm_86 | 4.0 GiB | 128-bit |       2100 |      75 W | gen3 x8   |
+-----+------------------------------------+-------+---------+---------+------------+-----------+-----------+

LIVE  util = share of time a kernel ran, not how busy the SMs were; rx, tx = PCIe
+-----+------+----------+------------------------+------------+---------+------+---------+---------+----+---------+
| gpu | util | mem util | memory used            |     SM MHz |   power | temp | rx MB/s | tx MB/s | P  | held by |
+-----+------+----------+------------------------+------------+---------+------+---------+---------+----+---------+
|   0 |   0% |       0% | .......... 0.1/4.0 GiB | 1500 (71%) | 15/75 W | 56 C |       0 |       0 | P0 | idle    |
+-----+------+----------+------------------------+------------+---------+------+---------+---------+----+---------+
```

`kernel-map` reads the CUDA fat binaries of every library in your Python
environment (PyTorch, cuBLAS, cuDNN, NCCL, vLLM, FlashAttention, ...) and the
Triton cache, without the CUDA toolkit. A device probe needs the PTX of a
kernel, so for each library it reports the GPU architectures with machine
code, those with PTX, how many kernels there are, and how many can carry a
probe on this GPU. `--kernels` lists them, `--grep attention` filters them.

## Status

| | |
|---|---|
| Host probes (T1 to T5) on vLLM | **works** on a Tesla T4, eager and CUDA Graph mode: live view, per-step and per-request tables |
| Device probe v1 (G1 attention, G2 KV cache write) | **ran** inside vLLM's Triton kernels on a T4 with unchanged model output (thread exit counts) |
| Device probe v2: per-block time, SM, launches | **written, not yet run on a GPU**: block duration histogram, blocks per SM, %globaltimer against the host clock |
| `gpu`, `kernel-map`, `doctor`, `profile` | **works** with any NVIDIA driver; run on the T4 server and an RTX 3050 laptop GPU (WSL) |
| Per-request GPU time from G1 and G2 | in progress: needs the sequence of each block from the kernel arguments |
| CUDA Graph mode and `vllm serve` for device probes | not yet: device probes run in one process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) |

On a Tesla T4, 600 of about 54,380 kernels in the vLLM environment carry
usable PTX, but of the kernels vLLM actually runs only the Triton ones do:
PyTorch, cuBLAS, and vLLM's own CUDA extension ship no PTX that compiles for
sm_75 ([gpus/tesla-t4/kernel-map.md](gpus/tesla-t4/kernel-map.md)). Newer
GPUs may look very different, which is the first open question
([docs/probes.md](docs/probes.md)).

## Tested GPUs

Every GPU has a profile in [gpus/](gpus/README.md) that extends one shared
baseline. A row moves right as each level is done.

| GPU | arch | server | model | kernel map | host probes (T) | device probes (G) | profile |
|---|---|---|---|---|---|---|---|
| Tesla T4 | sm_75 | vLLM 0.11.0, Triton attention | Qwen2.5-1.5B-Instruct, FP16 | done | eager and CUDA Graph | v1 in eager mode | [tesla-t4](gpus/tesla-t4) |

Not mapped yet, and the GPUs we most want a report from:

| arch | GPUs | what we expect to learn |
|---|---|---|
| sm_80 | A100, A30 | whether FlashAttention and cuBLAS carry PTX here |
| sm_86 | A10, A40, RTX 3090, RTX A6000 | the most common rented and desktop GPUs |
| sm_89 | L4, L40S, RTX 4090 | Ada, the common inference cards |
| sm_90 | H100, H200, GH200 | where vLLM's own kernels ship PTX |
| sm_100, sm_120 | B200, RTX 5090 | Blackwell, where cuBLAS ships its PTX |

`heidtrace profile new <gpu> --collect` fills the first two columns in a few
minutes. A copy of the empty profile is in [gpus/_template](gpus/_template).

## What you see

`heidtrace top` follows a trace while it is written, or replays it. It picks
the view from the trace:

**Kernel view** (gpu-kernels device probe):

| Panel | Shows |
|---|---|
| **GPU line** | utilisation, memory, SM clock, power, temperature, PCIe, and why the clocks are held down, at the same moment as the trace |
| **Kernels** | per probed kernel: launches and blocks per second, blocks per launch, block time average, p50, p99, and the sum of block time per second |
| **Block duration** | a log2 histogram of block durations, side by side for every kernel |
| **SM spread** | how many SMs each kernel used and how evenly, one character per SM |
| **Clocks** | the GPU %globaltimer against the host clock, the base for joining both sides |

**Host view** (host-events probe):

| Panel | Shows |
|---|---|
| **Engine** | steps per second, batch size, step time (p50, p99, max), the share of each step spent waiting for the GPU, launches, graph replays, and input copies per step |
| **Recent steps** | one row per step: batch size on the GPU, connections that got a token after it, and requests that join or leave |
| **Connections** | every open connection: chunks sent, time to first chunk, chunk rate, longest gap |
| **Kernels outside CUDA graphs** | the most launched kernels in the last second, with readable names |

Keys: `q` quit, `p` pause, `+` and `-` replay speed. Tables are ASCII by
default; `--unicode` draws box characters and bars, `--plain` prints frames
for a file or a pipe.

## Tracing an inference server

You need bpftime built with CUDA attach (see its README), clang for the
probes, and the CLI on `PATH`. Nothing needs root. `heidtrace doctor` checks
all of it.

```bash
export BPFTIME_SRC=/path/to/bpftime
export HEIDTRACE_ALLOWED_GPUS="1 2"   # on a shared machine, the GPUs you may use
export CUDA_VISIBLE_DEVICES=1
```

**Host probes**, around a vLLM session, with the live view in a second
terminal and the tables afterwards:

```bash
make -C probes/host-events BPFTIME_SRC=$BPFTIME_SRC
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/graph -- \
    heidtrace session --out out/graph/session --mode graph
heidtrace top out/graph/probe.out           # second terminal
heidtrace timeline out/graph                # iterations.csv, requests.csv, report.md
```

`heidtrace serve` and `heidtrace chat` do the same with your own prompts.

**Device probes** inside vLLM's Triton kernels. They need the
[`cuLaunchKernelEx` patch](patches/bpftime-cuLaunchKernelEx.patch) for
bpftime and the PTX from a Triton cache filled by one run without the agent
([probes/gpu-kernels](probes/gpu-kernels)):

```bash
make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/triton/ptx
VLLM_ENABLE_V1_MULTIPROCESSING=0 bash scripts/run.sh gpu-kernels out/g1 -- python offline.py
heidtrace top out/g1/probe.out
```

`scripts/run.sh` records `gpu.csv` (device counters on the trace clock) next
to every trace, so `top` shows the GPU line in both views, live and in
replay.

## Help wanted

heidtrace has been traced end to end on one GPU (Tesla T4) with one server
(vLLM). We are looking for people with other NVIDIA GPUs, from an RTX card to
A100, H100, L4, L40S, or Blackwell:

1. **Two minutes:** run `heidtrace doctor` and `heidtrace kernel-map` in the
   environment you serve from, after the server has run once, and open a
   [GPU report](https://github.com/heidelux/heidtrace/issues/new?template=new-result.yml).
   That alone answers which kernels can be probed on your GPU.
2. **An hour:** trace a vLLM session with the host probes.
3. **The real thing:** run the device probes inside the Triton kernels on
   your GPU, and tell us what the block times and SM spread look like.

Every GPU gets its own folder in [gpus/](gpus/README.md) with a profile that
extends one shared baseline and changes only what that GPU needs, so results
from different GPUs stay comparable. `heidtrace profile new <gpu> --collect`
starts one. The step-by-step guide is
[docs/contributing-a-gpu.md](docs/contributing-a-gpu.md).
Other inference servers (SGLang, TensorRT-LLM, llama.cpp), probes for more
kernels (FlashInfer, MoE, sampling), and AMD GPUs are in
[docs/roadmap.md](docs/roadmap.md). The kinds of contributors we are looking
for, and what each one needs to know, are in
[CONTRIBUTING.md](CONTRIBUTING.md#who-we-are-looking-for).

## Commands

| Command | Does |
|---|---|
| `heidtrace gpu` | live device counters from NVML, `--once` for a snapshot, `--csv` to record on the trace clock |
| `heidtrace kernel-map` | reads the fat binaries of the inference stack and maps which kernels can carry a device probe |
| `heidtrace profile` | lists the GPU profiles, shows one merged with the baseline, or creates one for this GPU |
| `heidtrace doctor` | checks the GPU, bpftime build and patch, Python stack, Triton cache, and leftovers; writes a report |
| `heidtrace top` | live view or `--replay` of a trace, host or kernel view |
| `heidtrace timeline` | per-step and per-request tables and a report for a host trace |
| `heidtrace session` | starts vLLM, sends 20 streaming requests in three phases, stops vLLM; `--profile <gpu>` takes the settings from a GPU profile |
| `heidtrace serve` | starts vLLM and keeps it running until Ctrl-C |
| `heidtrace chat` | sends prompts and prints the answers as they stream |
| `heidtrace launch-mix` | a known mix of CUDA launches, `--check` compares it with the probe |
| `heidtrace startup` | times `import torch` and CUDA start-up without and with the bpftime agent |

`heidtrace --help` lists every option.

## How it works

```text
  host (CPU)                                     device (GPU)
  +-------------------------------+              +-------------------------------+
  | vLLM API server   T1 tokens   |              | Triton attention   G1 blocks  |
  | vLLM engine       T2 launches |  -- PCIe --  | KV cache write     G2 blocks  |
  |                   T3 graphs   |              |   %globaltimer, %smid         |
  |                   T4 syncs    |              |                               |
  |                   T5 copies   |              |                               |
  +---------------+---------------+              +---------------+---------------+
                  | bpftime uprobes                              | bpftime eGPU (PTX patch)
                  v                                              v
            probe.out (CLOCK_MONOTONIC)                 GPU maps -> probe.out
                  \                                             /
                   +---------> heidtrace top / timeline <------+
                                         ^
                                   gpu.csv (NVML)
```

bpftime runs both kinds of probes in user space. Host probes are uprobes in
the server process. Device probes are compiled to PTX and patched into a
kernel when it loads. The device probe writes to GPU array maps with atomic
adds, so its memory does not grow with the grid. The full list of G and T
points is in [docs/probes.md](docs/probes.md).

## Layout

```text
gpus/                   the shared baseline, the profile template, and one folder per GPU
probes/gpu-kernels/     device probe for G1 and G2: block time, SM, launches
probes/host-events/     host probes T1 to T5
probes/launch-count/    launch counter, checked with heidtrace launch-mix
patches/                bpftime patch for cuLaunchKernelEx (Triton launches)
cli/                    the heidtrace CLI in Rust
  src/nvml.rs, gpu.rs       device counters
  src/fatbin.rs             fat binary, cubin, PTX, and LZ4 reader
  src/kernel_map.rs         the probe-able kernel map
  src/devprobe.rs           kernel view of top
  src/top.rs, timeline.rs   host view and tables
  src/doctor.rs             environment report
  src/profile.rs, toml.rs   GPU profiles over the baseline
scripts/run.sh          runs one probe around one command, with the safety checks
docs/                   observation points, event format, results, roadmap, known issues
```

The CLI is one Rust binary with one dependency (ratatui). It loads NVML and
libcuda at run time, so the same build runs on any Linux machine with glibc
2.39 or newer, with or without a GPU. The probes and their loaders are C
because they use the libbpf skeletons that bpftime intercepts.

## Running on a shared GPU server

- `run.sh` refuses to start unless `CUDA_VISIBLE_DEVICES` names exactly one
  GPU from `HEIDTRACE_ALLOWED_GPUS`.
- The bpftime shared-memory name carries your user name and the probe name,
  so runs never touch another user's state.
- `run.sh` sets `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` for host probes and warns
  if `/tmp/bpftime-fatbin-work.*` or shared memory is left behind.
  `heidtrace doctor` lists both too.
- `heidtrace session` and `heidtrace serve` start vLLM in their own process
  group and stop only that group.
- `heidtrace gpu`, `kernel-map`, and `doctor` only read.

## Results so far

One session of 20 streaming requests on a Tesla T4 with vLLM and
Qwen2.5-1.5B-Instruct, traced with the host probes: the batch sizes seen on
the GPU add up to exactly the tokens the clients received, and when clients
saw 34 to 41 ms between tokens the GPU had finished every step in under
19 ms, so the delay was in the API server. Details in
[docs/results-vllm-t4.md](docs/results-vllm-t4.md), the probe checks in
[docs/validation.md](docs/validation.md).

## Known issues

See [docs/known-issues.md](docs/known-issues.md). The biggest one is that
`import torch` becomes about 80 times slower with the bpftime agent
preloaded, so vLLM takes minutes to start under the probes. The overhead
during serving has not been measured cleanly yet.

## License

The eBPF probes in `probes/` are GPL-2.0. Everything else is MIT or
Apache-2.0, at your option. See [LICENSE](LICENSE).
