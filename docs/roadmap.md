# Roadmap

heidtrace is a research prototype. This page lists where it is going, roughly
in order. Each item is a good place to contribute; open an issue first so
work is not done twice.

## 1. Per-request GPU time (the core)

- **Block to sequence.** The attention kernels work on one sequence (or a
  segment of one) per block. Reading the kernel arguments inside the probe
  (query start offsets, sequence lengths, block tables) maps each block to
  the sequence it serves. With the step membership from the host probes, this
  gives GPU time per request.
- **Clock alignment.** Device probes stamp %globaltimer, host probes
  `CLOCK_MONOTONIC`. The kernel view already shows the offset against
  `CLOCK_REALTIME`; the next step is a fitted mapping with an error bound.
- **CUDA Graph mode.** In graph mode the kernels are launched by
  `cuGraphLaunch`, not one by one. The patched PTX must be in the graph when
  it is captured.
- **Two processes.** `vllm serve` runs the engine in its own process. The
  agent must be loaded into exactly one of them.

## 2. More kernels

- Triton kernels beyond attention: fused MoE, sampling, and the kernels
  `torch.compile` generates.
- FlashInfer and FlashAttention, where they ship PTX for the GPU
  (`heidtrace kernel-map` tells).
- GEMMs from cuBLAS and CUTLASS where PTX is present, likely only on some
  GPUs.

## 3. More GPUs

The kernel map per GPU architecture (sm_80, sm_86, sm_89, sm_90, sm_100,
sm_120) is the first result anyone can contribute. See
[contributing-a-gpu.md](contributing-a-gpu.md).

## 4. More servers

SGLang uses Triton and FlashInfer kernels and should be close to vLLM.
TensorRT-LLM and llama.cpp ship prebuilt kernels, so their map depends on
PTX. Each server needs its own host points for T1 to T5.

## 5. Other vendors

bpftime has a ROCm example (`example/gpu/rocm-counter`). AMD GPUs would need
a device probe path for their kernels and a counterpart of NVML for
`heidtrace gpu`.

## 6. Overhead and safety

- A clean overhead measurement for host and device probes during serving.
- The `import torch` slowdown under the agent ([known issue 1](known-issues.md)).
- Probes that cannot change the kernel's output: a check that compares
  greedy outputs with and without the probe on every run.
