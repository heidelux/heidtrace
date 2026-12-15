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
| G1 | attention (`kernel_unified_attention_2d` and `_3d`; `reduce_segments` later) | start, end, and SM of each thread block; later the sequence it works on | v2 records block time, SM, and launches (not yet run on a GPU); v1 thread exit counts ran on a T4 |
| G2 | KV cache write (`reshape_and_cache_kernel_flash`) | start, end, and SM of each block; later the tokens written per sequence | as G1 |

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

### Which kernels can be probed (so far)

Whether a kernel can be probed depends on its PTX being present for the target
GPU when it loads. `heidtrace kernel-map` on the Tesla T4 (sm_75), in the
Python environment that serves vLLM 0.11, found usable PTX in 7 of 34
libraries, 600 of about 54,380 kernels
([gpus/tesla-t4/kernel-map.md](../gpus/tesla-t4/kernel-map.md)):

| Library | PTX in the fatbin | Probe-able on T4 | Used by vLLM inference |
|---|---|---|---|
| Triton kernels (attention, KV cache, `reduce_segments`) | sm_75, in the Triton cache | yes, 4 kernels | yes |
| PyTorch `libtorch_cuda.so` | none | no | yes |
| cuBLAS / cuBLASLt (GEMM) | sm_120, plus one sm_52 helper kernel | 1 helper kernel | yes, the GEMMs are not probe-able |
| vLLM `_C`, `_moe_C` | sm_89 / sm_90, plus sm_52 | no | yes |
| cuSPARSELt, cuSPARSE | sm_52 and older | 454 and 56 kernels | no |
| torchvision, torchaudio | sm_50 | 46 and 21 kernels | no |

So far, every kernel vLLM runs on a T4 that can carry a device probe is a
Triton kernel. Older PTX (sm_50, sm_52) is compiled for newer GPUs by the
driver, which is why some libraries the server never calls show up as
probe-able.

`heidtrace kernel-map` builds this map for any GPU from the libraries in a
Python environment and the Triton cache, without the CUDA toolkit. CI maps
the `nvidia-curand-cu12` wheel on every push: its `libcurand.so.10` carries
machine code for 13 architectures (sm_50 to sm_121) but PTX only for sm_121,
the same pattern as cuBLAS above.

This map is the open direction of the project: finding more kernels that carry
usable PTX on the GPUs people actually run. Prebuilt libraries choose their
PTX targets per release, so the map on sm_80 and later may look different;
nobody has checked yet.
A map for another GPU is the most useful kind of contribution, see the README
"Help wanted".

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
