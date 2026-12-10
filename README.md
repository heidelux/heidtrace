# heidtrace

Request-level GPU tracing for LLM inference servers with eBPF.

heidtrace observes an inference server such as vLLM from the outside, without
changing its code. Host-side probes run in user space through
[bpftime](https://github.com/eunomia-bpf/bpftime) on the CUDA driver library
and on the event loop of the API server. The goal is to connect GPU work
(kernel launches, CUDA Graph replays, and later the work inside an attention
kernel) to the requests that it serves.

> Status: research code from an undergraduate thesis at Institut Teknologi
> Bandung. Host-side tracing works on vLLM 0.11.0. Device-side probes are not
> written yet.

## Layout

```text
probes/common.mk          shared build rules for all probes
probes/launch-count/      counts launch calls per process (first probe, checked against CUPTI)
probes/host-events/       timestamped events for every host-side observation point
scripts/run.sh            runs one probe around one command, with the safety checks
workloads/launch_mix.py   known mix of eager launches and graph replays
workloads/vllm_session.py starts vLLM and sends a fixed set of streaming requests
analysis/timeline.py      turns a host-events run into per-iteration and per-request tables
tools/top.py              live terminal view of a running host-events trace
tools/startup_split.py    times the start-up steps that the agent slows down
docs/                     event format and known issues
```

## Observation points

| Point | What it shows | Where it is probed |
|---|---|---|
| T1 | a token is streamed to a client | `uv_accept`, `uv_tcp_getpeername`, `uv_close`, and uvloop `UVStream.write` in the API server |
| T2 | a kernel is launched | `cuLaunchKernel`, `cuLaunchKernelEx`, and the calls that name kernels |
| T3 | a CUDA Graph is replayed | `cuGraphLaunch` |
| T4 | the engine waits for the GPU | `cuStreamSynchronize`, `cuEventSynchronize`, `cuCtxSynchronize` (entry and return), `cuEventRecord` |
| T5 | inputs are copied to the GPU | `cuMemcpyHtoDAsync`, plus `cuMemcpyDtoHAsync` and `cuMemcpyAsync` |

All `_ptsz` variants are probed as well. Every event carries a
`CLOCK_MONOTONIC` timestamp, the same clock as Python `time.monotonic_ns()`,
so events can be compared with times recorded by the client. The event format
is described in [docs/events.md](docs/events.md).

## Results so far

On a Tesla T4 with vLLM 0.11.0 and Qwen2.5-1.5B-Instruct, one session of 20
streaming requests (sequential, burst, staggered):

| | CUDA Graph mode | eager mode |
|---|---|---|
| events, dropped | 88,018, 0 | 110,526, 0 |
| engine iterations in the serving window | 291 | 252 |
| sum of batch sizes from the token copy (T4/T5) | 699 | 677 |
| tokens received by the clients | 699 | 677 |
| requests matched to a connection (T1) | 20 of 20 | 20 of 20 |
| iterations where T1 batch membership equals the GPU batch size | 97.9% | 100% |
| launches and graph launches per decode iteration | 22 and 1 | 361 and 0 |

In CUDA Graph mode the API server sometimes sends two tokens in one chunk, so
a few iterations show fewer connections than sequences. Every iteration with
extra input copies (T5) is one where a request joined or left the batch.

## Tested setup

- NVIDIA Tesla T4 (compute capability 7.5), driver 595.112.07
- bpftime commit `cf91dcd` built with CUDA attach and the LLVM JIT
- PyTorch 2.8.0+cu128, vLLM 0.11.0 with the Triton attention backend, uvloop 0.23.0
- Qwen2.5-1.5B-Instruct in FP16

## Quick start

Build bpftime with CUDA attach enabled first (see the bpftime README).

```bash
export BPFTIME_SRC=/path/to/bpftime
export HEIDTRACE_ALLOWED_GPUS="1 2"
export CUDA_VISIBLE_DEVICES=1
make -C probes/launch-count BPFTIME_SRC=$BPFTIME_SRC
make -C probes/host-events BPFTIME_SRC=$BPFTIME_SRC
```

Check the probe against a known workload. Run `b` minus run `a` should be
+100 kernel launches and +50 graph launches, which CUPTI confirms:

```bash
bash scripts/run.sh launch-count out/a -- python workloads/launch_mix.py --eager 100 --replays 50
bash scripts/run.sh launch-count out/b -- python workloads/launch_mix.py --eager 200 --replays 100
python workloads/launch_mix.py --eager 100 --replays 50 --cupti
```

Trace a vLLM session and build the tables:

```bash
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/graph -- \
    python workloads/vllm_session.py --out out/graph/session --mode graph
python analysis/timeline.py out/graph
```

`TARGET_SETS_PRELOAD=1` lets `vllm_session.py` give the agent to `vllm serve`
only, so the client itself is not traced. Each run writes `probe.out`,
`probe.log`, and `target.log`. The analysis writes `iterations.csv`,
`requests.csv`, and `report.md` to `out/graph/analysis/`.

## Live view

While a host-events run is going, follow it from a second terminal:

```bash
python tools/top.py out/graph/probe.out
```

The view refreshes every second and shows four framed tables. In a terminal,
new requests are green, requests that leave and long gaps are yellow, and a
step whose connections differ from the GPU batch is red. Use `--ascii` when
the terminal cannot draw box characters and `--no-color` to turn colors off.

- **Engine**: steps per second, batch size, step time (p50, p99, max), the
  share of each step spent waiting for the GPU, and launches, graph replays,
  and input copies per step.
- **Recent steps**: one row per step with its batch size on the GPU side, the
  number of connections that got data after it, and notes when requests
  join or leave the batch.
- **Connections**: every open connection with its chunks, time to the first
  chunk, chunk rate, and the longest gap between two chunks. A long gap
  shows a request that waited behind another request's prefill.
- **Kernels outside CUDA graphs**: the most launched kernels in the last
  second.

A finished run can be played back in its own time, which is useful for demos
because it skips the slow start-up:

```bash
python tools/top.py out/graph/probe.out --replay --speed 0.5
```

## Using it on a shared machine

- `HEIDTRACE_ALLOWED_GPUS` lists the GPUs you may use. `run.sh` refuses to
  start unless `CUDA_VISIBLE_DEVICES` names exactly one of them.
- The bpftime shared-memory name contains your user name and the probe name,
  so runs never touch another user's bpftime state.
- `run.sh` sets `BPFTIME_CUDA_DISABLE_CUOBJDUMP=1` and warns if
  `/tmp/bpftime-fatbin-work.*` directories or shared memory are left behind.
- `vllm_session.py` starts vLLM in its own process group and stops only that
  group.
- No step needs root.

## Known issues

See [docs/known-issues.md](docs/known-issues.md). The most important one is
that `import torch` becomes about 80 times slower when the bpftime agent is
preloaded, which makes vLLM start-up take more than five minutes.
