<div align="center">

# heidtrace

**See which request every GPU kernel is working for.**

Request-level GPU tracing for LLM inference servers, built on eBPF in user space.
No changes to the server, no rebuild of the model, no root.

![eBPF](https://img.shields.io/badge/eBPF-bpftime-orange)
![CUDA](https://img.shields.io/badge/CUDA-driver%20API-76B900)
![vLLM](https://img.shields.io/badge/vLLM-0.11-blue)
![Rust](https://img.shields.io/badge/CLI-Rust-B7410E)

<img src="docs/img/top-demo.gif" alt="heidtrace top replaying a vLLM session" width="820">

<sub>`heidtrace top` replaying 20 streaming requests on vLLM 0.11 (Tesla T4, CUDA Graph mode) at half speed.</sub>

</div>

## Why

An inference server batches many requests into each GPU step, so a slow
token cannot be explained from the GPU side or from the request side alone.
heidtrace joins the two. It follows every engine step on the GPU (kernel
launches, CUDA Graph replays, input copies, the sync that waits for the
tokens) and every token the API server streams to a client, all on one clock.
From that it shows which requests were in each step, whether a slow token
was lost on the GPU or in the API server, and which kernels run outside the
captured graphs.

## How it works

```mermaid
flowchart LR
    client[clients] -- HTTP stream --> api
    subgraph vllm[vLLM, unmodified]
        api[API server<br/>uvloop]
        engine[engine core<br/>PyTorch + Triton]
    end
    engine --> cuda[libcuda]
    api -. T1 token sent .-> probes
    cuda -. "T2 kernel launch<br/>T3 graph replay<br/>T4 sync<br/>T5 input copy" .-> probes
    probes[eBPF uprobes<br/>bpftime agent] --> ring[(ring buffer)]
    ring --> loader[host_events] --> file[probe.out]
    file --> top[heidtrace top<br/>live view]
    file --> timeline[heidtrace timeline<br/>tables and report]
```

The probes are ordinary eBPF programs. [bpftime](https://github.com/eunomia-bpf/bpftime)
runs them inside the server processes as user-space uprobes, so no kernel
privileges are needed.

| Point | What it shows | Where it is probed |
|---|---|---|
| T1 | a token is streamed to a client | `uv_accept`, `uv_tcp_getpeername`, `uv_close`, and uvloop `UVStream.write` in the API server |
| T2 | a kernel is launched | `cuLaunchKernel`, `cuLaunchKernelEx`, and the calls that name kernels |
| T3 | a CUDA Graph is replayed | `cuGraphLaunch` |
| T4 | the engine waits for the GPU | `cuStreamSynchronize`, `cuEventSynchronize`, `cuCtxSynchronize`, `cuEventRecord` |
| T5 | inputs are copied to the GPU | `cuMemcpyHtoDAsync`, plus `cuMemcpyDtoHAsync` and `cuMemcpyAsync` |

All `_ptsz` variants are probed too. Every event carries a `CLOCK_MONOTONIC`
timestamp, the same clock as Python `time.monotonic_ns()`, so events line up
with times recorded by the client. The format is in [docs/events.md](docs/events.md).

## What it found on vLLM

One session of 20 streaming requests (sequential, a burst of 8, and 8
staggered) on a Tesla T4 with Qwen2.5-1.5B-Instruct:

| | CUDA Graph mode | eager mode |
|---|---:|---:|
| events recorded, dropped | 88,018, 0 | 110,526, 0 |
| engine steps while serving | 291 | 252 |
| sum of batch sizes seen on the GPU | **699** | **677** |
| tokens received by the clients | **699** | **677** |
| requests matched to their connection | 20 of 20 | 20 of 20 |
| steps where streamed tokens match the GPU batch | 97.9% | 100% |
| decode step, median | 15.0 ms | 22.2 ms |
| kernel launches per decode step | 22 + 1 graph replay | 361 |

- The batch size read from the token copy adds up to exactly the number of
  tokens the clients received.
- While new requests arrive during streaming, clients see gaps of 34 to 41 ms
  between tokens. In the same phase the engine runs its steps back to back
  (at most 0.5 ms apart) and no step takes longer than 18.8 ms (CUDA Graph)
  or 23.9 ms (eager). The delay is in the API server, not on the GPU.
- In CUDA Graph mode the API server then sends two tokens in one chunk,
  which explains the remaining 2.1%.
- A short prompt that joins a running batch adds only 1 to 2 ms to its step.
  Every step that copies extra input buffers to the GPU is one where a
  request joined or left the batch.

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

### Check the probe against CUPTI

`probes/launch-count` counts launches per process. Run `b` minus run `a`
should give +100 kernel launches and +50 graph launches, which CUPTI confirms:

```bash
make -C probes/launch-count BPFTIME_SRC=$BPFTIME_SRC
bash scripts/run.sh launch-count out/a -- python workloads/launch_mix.py --eager 100 --replays 50
bash scripts/run.sh launch-count out/b -- python workloads/launch_mix.py --eager 200 --replays 100
python workloads/launch_mix.py --eager 100 --replays 50 --cupti
```

## Layout

```text
probes/host-events/        eBPF probes and loader for T1 to T5
probes/launch-count/       launch counter, checked against CUPTI
probes/common.mk           shared build rules for the probes
cli/                       heidtrace CLI in Rust: session, top, and timeline
scripts/run.sh             runs one probe around one command, with the safety checks
scripts/build-cli.sh       builds the CLI as one static binary
workloads/launch_mix.py    known mix of eager launches and graph replays
tools/startup_split.py     times the start-up steps the bpftime agent slows down
docs/                      event format and known issues
```

The session client and the analysis are Rust. `launch_mix.py` and
`startup_split.py` stay in Python because the Python code they run is what
gets measured. The loader is C because it uses the libbpf skeleton that
bpftime intercepts.

## Running on a shared GPU server

- `run.sh` refuses to start unless `CUDA_VISIBLE_DEVICES` names exactly one
  GPU from `HEIDTRACE_ALLOWED_GPUS`.
- The bpftime shared-memory name carries your user name and the probe name,
  so runs never touch another user's state.
- `run.sh` sets `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` and warns if
  `/tmp/bpftime-fatbin-work.*` directories or shared memory are left behind.
- `heidtrace session` starts vLLM in its own process group and stops only
  that group, also when the session is interrupted.
- The CLI is one static binary. Copy it to a directory of your own and add
  that to `PATH` in your environment script.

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
so vLLM takes more than five minutes to start under the probes. The overhead
during serving has not been measured yet.
