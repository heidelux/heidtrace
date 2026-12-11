<div align="center">

# heidtrace

**See which request every GPU kernel is working for, from inside the kernel.**

Request-level GPU tracing for LLM inference servers, with eBPF on the host and inside the GPU.
No changes to the server, no rebuild of the model, no root.

![eBPF](https://img.shields.io/badge/eBPF-bpftime-orange)
![CUDA](https://img.shields.io/badge/CUDA-driver%20API-76B900)
![vLLM](https://img.shields.io/badge/vLLM-0.11-blue)
![Rust](https://img.shields.io/badge/CLI-Rust-B7410E)

<img src="docs/img/demo.gif" alt="heidtrace chat sending prompts to vLLM next to heidtrace top tracing the same run" width="900">

<sub>Left, `heidtrace chat` sends two short prompts and one long one to Qwen2.5-1.5B-Instruct on vLLM 0.11 (Tesla T4). Right, `heidtrace top` traces the same run.
Rendered from one recorded run. Both terminals use the trace clock, so they line up to 100 ms.
The port printed after each answer is the row in CONNECTIONS.</sub>

</div>

## Why

An inference server packs many requests into every GPU step. When one token
is slow, the GPU profiler sees kernels but no requests, and the request
metrics see latency but no kernels. Nothing in between says which request
the GPU was working for, or whether the time went to the GPU at all.

heidtrace closes that gap with eBPF on both sides of the PCIe bus:

- **inside the GPU**, eBPF probes are patched into the kernels themselves
  and record what each thread block did;
- **on the host**, eBPF uprobes follow every launch, sync, copy, and every
  token the server streams to a client.

Both land on one clock and are joined per request. As far as we know, no
other tool combines in-kernel GPU probes with request identity.

| | sees GPU kernels | sees requests | own code inside the kernel | no server changes |
|---|:-:|:-:|:-:|:-:|
| GPU profilers (Nsight, CUPTI) | yes | no | no | yes |
| GPU binary instrumentation (NVBit) | yes | no | yes | yes |
| request metrics, APM | no | yes | no | needs an SDK |
| **heidtrace** | **yes** | **yes** | **yes** | **yes** |

## How it works

```mermaid
flowchart LR
    client[clients] --> server
    subgraph server[inference server, unmodified]
        api[API server] --> engine[engine]
    end
    subgraph gpu[GPU]
        kernels[kernels<br/>with eBPF probes G]
    end
    engine -- CUDA driver --> kernels
    api -. "T: tokens out" .-> maps
    engine -. "T: launches, syncs, copies" .-> maps
    kernels -. "G: per block" .-> maps
    maps[(eBPF maps)] --> heidtrace[heidtrace<br/>per-request view]
```

[bpftime](https://github.com/eunomia-bpf/bpftime) runs ordinary eBPF programs
in user space and, through its eGPU path, inside CUDA kernels. No root and no
kernel module are needed. G points are device probes and T points are host
probes. The full list is in [docs/probes.md](docs/probes.md).

## Status

| | |
|---|---|
| Host probes (T1 to T5) on vLLM | **works**: eager and CUDA Graph mode, live view, per-step and per-request tables |
| Device probes in Triton kernels (G1 attention, G2 KV cache write) | **prototype**: probes fire inside vLLM's kernels with unchanged output ([probes/gpu-kernels](probes/gpu-kernels)) |
| Per-request GPU time from G1 and G2 | in progress |
| Prebuilt kernels (cuBLAS, PyTorch) | needs PTX for the target GPU, see below |

Any kernel that ships PTX can be probed, not only Triton. Triton kernels
always have it because they are compiled at run time. Prebuilt libraries
often ship machine code only, so whether their kernels can be probed depends
on the GPU and the build.

### Help wanted

heidtrace has been tested on one GPU (Tesla T4) with one server (vLLM).
The most useful contributions are:

- runs on other NVIDIA GPUs, where more prebuilt kernels carry usable PTX;
- other inference servers (SGLang, TensorRT-LLM, llama.cpp);
- device probes for more kernels (GEMM, MoE, sampling);
- other GPU vendors, once an eBPF runtime can reach their kernels.

Open an issue with your GPU, server, and what you want to see.

## First results

One session of 20 streaming requests on a Tesla T4 with vLLM and
Qwen2.5-1.5B-Instruct, traced with the host probes:

- The batch sizes seen on the GPU add up to exactly the tokens the clients
  received (699 of 699 in CUDA Graph mode).
- Clients saw 34 to 41 ms gaps between tokens while the GPU finished every
  step in under 19 ms. The delay was in the API server, not on the GPU.
- A short prompt joining a running batch added only 1 to 2 ms to its step.

Full numbers are in [docs/results-vllm-t4.md](docs/results-vllm-t4.md).

## Quick start

You need bpftime built with CUDA attach (see its README), a C toolchain with
clang for the probes, and Rust for the CLI. Nothing needs root.

```bash
export BPFTIME_SRC=/path/to/bpftime
export HEIDTRACE_ALLOWED_GPUS="1 2"   # GPUs you may use
export CUDA_VISIBLE_DEVICES=1

make -C probes/host-events BPFTIME_SRC=$BPFTIME_SRC
bash scripts/build-cli.sh             # installs heidtrace to ~/.local/bin
```

Trace a vLLM session, watch it live from a second terminal, and build the
tables afterwards:

```bash
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/graph -- \
    heidtrace session --out out/graph/session --mode graph

heidtrace top out/graph/probe.out          # second terminal, while it runs
heidtrace timeline out/graph               # iterations.csv, requests.csv, report.md
```

Or start vLLM under the probes and send your own prompts, with three
terminals:

```bash
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/chat -- \
    heidtrace serve --out out/chat/serve      # terminal 1, Ctrl-C stops vLLM
heidtrace chat                                # terminal 2, one prompt per line
heidtrace top out/chat/probe.out              # terminal 3
```

Play back a finished run without waiting for vLLM to start:

```bash
heidtrace top out/graph/probe.out --replay --speed 0.5
```

Keys: `q` quit, `p` pause, `+` and `-` change the replay speed. Tables use
ASCII by default. Add `--unicode` for box-drawing characters, `--no-color` to
turn colors off, or `--plain` to print frames to a file.

### The live view

| Panel | Shows |
|---|---|
| **Engine** | steps per second, batch size, step time (p50, p99, max), the share of each step spent waiting for the GPU, and launches, graph replays, and input copies per step |
| **Recent steps** | one row per step: batch size on the GPU, connections that got a token after it, and notes when requests join or leave |
| **Connections** | every open connection: chunks sent, time to first chunk, chunk rate, and the longest gap between two chunks |
| **Kernels outside CUDA graphs** | the most launched kernels in the last second, with readable names |

Green marks requests that join, yellow marks requests that leave and gaps
longer than twice the median step, and red marks a step where the connections
that got data differ from the GPU batch.

The probes were checked against exact launch counts and CUPTI, see
[docs/validation.md](docs/validation.md).

## Commands

| Command | Does |
|---|---|
| `heidtrace session` | starts vLLM, sends 20 streaming requests in three phases, records every chunk, and stops vLLM |
| `heidtrace serve` | starts vLLM and keeps it running until Ctrl-C |
| `heidtrace chat` | sends prompts and prints the answers as they stream, with time to first token and the connection port |
| `heidtrace top` | the live view, or `--replay` for a finished run |
| `heidtrace timeline` | per-step and per-request tables and a report for one run |
| `heidtrace launch-mix` | a known mix of CUDA launches, and `--check` to compare with the probe |
| `heidtrace startup` | times `import torch` and CUDA start-up without and with the bpftime agent |

`heidtrace --help` lists every option.

## Layout

```text
probes/host-events/        eBPF probes and loader for T1 to T5
probes/launch-count/       launch counter, checked with heidtrace launch-mix
probes/gpu-kernels/        device probe prototype for G1 and G2
patches/                   bpftime patch for cuLaunchKernelEx (Triton launches)
probes/common.mk           shared build rules for the probes
cli/                       heidtrace CLI in Rust, every command above
scripts/run.sh             runs one probe around one command, with the safety checks
scripts/build-cli.sh       builds the CLI as one binary
docs/                      observation points, event format, results, known issues
```

Everything outside the probes is Rust. The probes and their loaders are C
because they use the libbpf skeletons that bpftime intercepts.

## Running on a shared GPU server

- `run.sh` refuses to start unless `CUDA_VISIBLE_DEVICES` names exactly one
  GPU from `HEIDTRACE_ALLOWED_GPUS`.
- The bpftime shared-memory name carries your user name and the probe name,
  so runs never touch another user's state.
- `run.sh` sets `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` and warns if
  `/tmp/bpftime-fatbin-work.*` directories or shared memory are left behind.
- `heidtrace session` and `heidtrace serve` start vLLM in their own process
  group and stop only that group, also when they are interrupted.
- The CLI is one binary that needs only glibc. Copy it to a directory of your
  own and add that to `PATH` in your environment script.

## Tested setup

| | |
|---|---|
| GPU | NVIDIA Tesla T4 (compute capability 7.5), driver 595.112.07 |
| eBPF runtime | bpftime `cf91dcd` with CUDA attach and the LLVM JIT |
| Server | vLLM 0.11.0, Triton attention backend, uvloop 0.23.0 |
| Framework | PyTorch 2.8.0+cu128 |
| Model | Qwen2.5-1.5B-Instruct, FP16 |

## Known issues

See [docs/known-issues.md](docs/known-issues.md). The biggest one is that
`import torch` becomes about 80 times slower with the bpftime agent preloaded,
so vLLM takes more than five minutes to start under the probes.
`heidtrace startup` measures it in one command. The overhead during serving
has not been measured yet.

## License

The eBPF probes in `probes/` are GPL-2.0. Everything else is MIT or
Apache-2.0, at your option. See [LICENSE](LICENSE).
