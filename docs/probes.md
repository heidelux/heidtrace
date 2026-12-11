# Observation points

heidtrace has two kinds of probes. Device probes (G) run inside GPU kernels.
Host probes (T) run on the CPU, in the server process.

## Device probes

Device probes are eBPF programs that bpftime compiles to PTX and patches into
a GPU kernel when the kernel is loaded (the eGPU path of bpftime). They fire
on the GPU, once per thread or per block, and write to eBPF maps that the
host can read.

| Point | Kernel | What it records | Status |
|---|---|---|---|
| G1 | attention (`kernel_unified_attention_2d` and `_3d`, plus `reduce_segments`) | start and end of each thread block, and the sequence it works on | prototype counts every exit; per-block timing in progress |
| G2 | KV cache write (`reshape_and_cache_kernel_flash`) | tokens written for each sequence | prototype counts every exit; per-sequence count in progress |

A kernel can be probed only if its PTX is available when it loads.

- Triton compiles its kernels to PTX at run time, so every Triton kernel in
  vLLM can be probed.
- Kernels from prebuilt libraries (PyTorch, cuBLAS, the vLLM `_C` extension)
  usually ship machine code for specific GPU generations and PTX for only a
  few. On a Tesla T4 (sm_75) none of them carry usable PTX, so they cannot be
  probed this way.
- Triton launches its kernels with `cuLaunchKernelEx`. Stock bpftime does not
  hook that call yet, so device probes on Triton kernels need a small bpftime
  patch.

## Host probes

Host probes are user-space uprobes that bpftime runs inside the server
process. They give the request context: which step is running, which
requests are in it, and when the GPU is done.

| Point | What it shows | Where it is probed |
|---|---|---|
| T1 | a token is streamed to a client | `uv_accept`, `uv_tcp_getpeername`, `uv_close`, and uvloop `UVStream.write` in the API server |
| T2 | a kernel is launched | `cuLaunchKernel`, `cuLaunchKernelEx`, and the calls that name kernels (`cuModuleGetFunction`, `cuLibraryGetKernel`, `cuKernelGetFunction`) |
| T3 | a CUDA Graph is replayed | `cuGraphLaunch` |
| T4 | the engine waits for the GPU | `cuStreamSynchronize`, `cuEventSynchronize`, `cuCtxSynchronize`, `cuEventRecord` |
| T5 | data is copied between host and GPU | `cuMemcpyHtoDAsync` (inputs in), `cuMemcpyDtoHAsync` (sampled tokens out), `cuMemcpyAsync` |

All `_ptsz` variants are probed too. Every host event carries a
`CLOCK_MONOTONIC` timestamp, the same clock `heidtrace session` and
`heidtrace chat` record on the client side. The output format is in
[events.md](events.md).

uprobes on the system libc never fire under the bpftime agent, which is why
T1 uses libuv and uvloop instead of `send` or `write`
([known issue 3](known-issues.md)).
