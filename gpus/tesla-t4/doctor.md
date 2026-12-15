## heidtrace doctor

heidtrace 0.1.0: 0 failed, 0 warnings

| | | check | result |
|---|---|---|---|
| system | info | kernel | 7.0.0-44-generic |
| system | info | glibc | 2.43 |
| system | info | CPU | Intel(R) Xeon(R) Gold 6252 CPU @ 2.10GHz, 96 threads |
| system | ok | free disk, home | 5.8 GiB |
| system | ok | free disk, /tmp | 249.1 GiB |
| GPU | ok | driver | 595.112.07, CUDA 13.2 |
| GPU | info | GPU 0 (not visible) | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | info | GPU 1 | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | info | GPU 2 (not visible) | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | info | GPU 3 (not visible) | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | info | GPU 4 (not visible) | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | info | GPU 5 (not visible) | Tesla T4, sm_75, 40 SMs, 15 GiB |
| GPU | ok | CUDA_VISIBLE_DEVICES | 1 |
| GPU | ok | HEIDTRACE_ALLOWED_GPUS | "1 2" |
| bpftime | info | source | ~/ta/src/bpftime at cf91dcd |
| bpftime | ok | agent | ~/ta/src/bpftime/build/runtime/agent/libbpftime-agent.so |
| bpftime | ok | syscall server | ~/ta/src/bpftime/build/runtime/syscall-server/libbpftime-syscall-server.so |
| bpftime | ok | CUDA attach | enabled |
| bpftime | ok | LLVM JIT | enabled |
| bpftime | ok | cuLaunchKernelEx hook | present (Triton kernels can be probed) |
| Python | info | python | 3.12.16 |
| Python | info | torch | 2.8.0+cu128 |
| Python | info | triton | 3.4.0 |
| Python | info | vllm | 0.11.0 |
| Python | info | xformers | 0.0.32.post1 |
| Python | info | uvloop | 0.23.0 |
| Python | info | transformers | 4.55.2 |
| Python | ok | Triton PTX cache | 7 files in ~/ta/cache/triton |
| leftovers | ok | /tmp/bpftime-fatbin-work.* | none of yours |
| leftovers | ok | /dev/shm bpftime maps | none of yours |
