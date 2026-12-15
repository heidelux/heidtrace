# Kernel map for sm_75

GPU: Tesla T4 (GPU 1)  
Driver: 595.112.07, CUDA 13.2  
heidtrace 0.1.0

7 of 34 libraries, 600 of about 54380 kernels can carry a device probe.

| library | size | SASS for | PTX for | runs natively | kernels | device probe |
|---|--:|---|---|---|--:|---|
| `Triton cache (~/ta/cache/triton)` | 411 KB | - | 75 | no | 4 | yes, 4 kernels |
| `torch/lib/libtorch_cuda.so` | 968 MB | 70 75 80 86 89 90 100 120 | - | yes | 20,881 | no, no PTX |
| `nvidia/cublas/lib/libcublasLt.so.12` | 717 MB | 50 60 61 70 75 80 86 89 90 100 120 | 52 120 | yes | 3,250 | yes, 1 kernel |
| `vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so` | 594 MB | 80 90 | - | no | 3,541 | no, no PTX |
| `nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9` | 522 MB | 50 60 61 70 75 80 86 90 100 103 120 121 | 120 | yes | 1,424 | no, PTX only for newer GPUs (120) |
| `nvidia/cusparselt/lib/libcusparseLt.so.0` | 431 MB | 52 80 86 87 89 90 100 120 | 52 80 86 89 90 100 120 | no | 572 | yes, 454 kernels |
| `nvidia/nccl/lib/libnccl.so.2` | 410 MB | 50 60 61 70 80 90 100 120 | 120 | yes | 600 | no, PTX only for newer GPUs (120) |
| `nvidia/cusparse/lib/libcusparse.so.12` | 370 MB | 50 52 60 61 70 75 80 86 89 90 100 101 120 | 50 52 60 61 90 100 101 120 | yes | 4,534 | yes, 56 kernels |
| `vllm/_C.abi3.so` | 352 MB | 52 70 75 80 87 89 90 100 120 | 52 89 90 | yes | 2,009 | no usable PTX (52 89 90) |
| `xformers/flash_attn_3/_C.so` | 321 MB | 80 90 | 80 | no | 2,033 | no, PTX only for newer GPUs (80) |
| `nvidia/cudnn/lib/libcudnn_adv.so.9` | 272 MB | 50 60 61 70 75 80 86 90 100 120 | 120 | yes | 3,893 | no, PTX only for newer GPUs (120) |
| `nvidia/cufft/lib/libcufft.so.11` | 266 MB | 52 | - | no | 0 | no, no PTX |
| `nvidia/cusolver/lib/libcusolver.so.11` | 232 MB | 50 60 61 70 75 80 86 89 90 100 101 120 | 80 86 89 90 100 101 120 | yes | 2,555 | no, PTX only for newer GPUs (80 86 89 90 100 101 120) |
| `vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so` | 187 MB | 80 | 80 | no | 1,250 | no, PTX only for newer GPUs (80) |
| `nvidia/cusolver/lib/libcusolverMg.so.11` | 154 MB | 50 60 61 70 75 80 86 89 90 100 101 120 | 80 86 89 90 100 101 120 | yes | 1,210 | no, PTX only for newer GPUs (80 86 89 90 100 101 120) |
| `vllm/_moe_C.abi3.so` | 135 MB | 70 75 80 87 89 90 100 120 | 90 | yes | 160 | no, PTX only for newer GPUs (90) |
| `nvidia/curand/lib/libcurand.so.10` | 130 MB | 50 60 70 75 80 86 89 90 100 101 120 | 120 | yes | 281 | no, PTX only for newer GPUs (120) |
| `nvidia/cudnn/lib/libcudnn_ops.so.9` | 122 MB | 50 60 61 70 80 90 100 120 | 120 | yes | 2,275 | no, PTX only for newer GPUs (120) |
| `torch/lib/libtorch_cuda_linalg.so` | 122 MB | 50 60 70 80 86 90 100 120 | - | yes | 1,724 | no, no PTX |
| `nvidia/cublas/lib/libcublas.so.12` | 111 MB | 50 60 61 70 75 80 86 90 100 120 | 120 | yes | 577 | no, PTX only for newer GPUs (120) |
| `cupy/cuda/thrust.cpython-312-x86_64-linux-gnu.so` | 75 MB | 50 52 60 61 70 75 80 86 89 90 100 120 | 100 | yes | 548 | no, PTX only for newer GPUs (100) |
| `cupy/cuda/cub.cpython-312-x86_64-linux-gnu.so` | 46 MB | 50 52 60 61 70 75 80 86 89 90 100 120 | 100 | yes | 383 | no, PTX only for newer GPUs (100) |
| `xformers/_C.so` | 44 MB | 75 80 90 | 80 | yes | 108 | no, PTX only for newer GPUs (80) |
| `nvidia/cudnn/lib/libcudnn_engines_runtime_compiled.so.9` | 22 MB | 50 60 61 70 75 80 86 90 100 120 | 120 | yes | 3 | no, PTX only for newer GPUs (120) |
| `cupy/random/_generator_api.cpython-312-x86_64-linux-gnu.so` | 13 MB | 50 52 60 61 70 75 80 86 89 90 100 120 | 100 | yes | 48 | no, PTX only for newer GPUs (100) |
| `torchvision/_C.so` | 10 MB | 50 60 70 75 80 86 90 100 120 | 50 | yes | 46 | yes, 46 kernels |
| `torchvision.libs/libnvjpeg.8dd2b5e6.so.12` | 7 MB | 50 52 60 61 70 75 80 86 89 90 100 101 120 | 120 | yes | 243 | no, PTX only for newer GPUs (120) |
| `torchaudio/lib/libctc_prefix_decoder.so` | 7 MB | 50 60 70 75 80 86 90 100 120 | 50 | yes | 18 | yes, 18 kernels |
| `vllm/_flashmla_C.abi3.so` | 6 MB | 90 100 | - | no | 43 | no, no PTX |
| `nvidia/cudnn/lib/libcudnn_cnn.so.9` | 6 MB | 50 60 61 70 75 80 86 90 100 120 | 120 | yes | 134 | no, PTX only for newer GPUs (120) |
| `torchaudio/lib/libtorchaudio.so` | 3 MB | 50 60 70 75 80 86 90 100 120 | 50 | yes | 21 | yes, 21 kernels |
| `nvidia/cufile/lib/libcufile.so.0` | 3 MB | 60 61 62 70 72 75 80 86 | 80 | yes | 5 | no, PTX only for newer GPUs (80) |
| `nvidia/cufft/lib/libcufftw.so.11` | 2 MB | 52 | - | no | 0 | no, no PTX |
| `vllm/_flashmla_extension_C.abi3.so` | 879 KB | 90 100 | - | no | 7 | no, no PTX |

## Probe-able kernels

| kernel | PTX | library |
|---|---|---|
| `kernel_unified_attention_2d` | sm_75 | `Triton cache (~/ta/cache/triton)` |
| `kernel_unified_attention_3d` | sm_75 | `Triton cache (~/ta/cache/triton)` |
| `reduce_segments` | sm_75 | `Triton cache (~/ta/cache/triton)` |
| `reshape_and_cache_kernel_flash` | sm_75 | `Triton cache (~/ta/cache/triton)` |
| `cask__5x_cublas::nopHardwareDetection` | sm_52 | `nvidia/cublas/lib/libcublasLt.so.12` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [transform, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel2 [gemm, kernel]` | sm_52 | `nvidia/cusparselt/lib/libcusparseLt.so.0` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `cutlass::Kernel [gemm, kernel]` | sm_50 | `nvidia/cusparse/lib/libcusparse.so.12` |
| `vision::ops::_GLOBAL__N__9a0184f7_13_nms_kernel_cu_421f99d8_2100::nms_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__9a0184f7_13_nms_kernel_cu_421f99d8_2100::nms_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__9a0184f7_13_nms_kernel_cu_421f99d8_2100::nms_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__9a0184f7_13_nms_kernel_cu_421f99d8_2100::gather_keep_from_mask` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__422cf592_18_roi_pool_kernel_cu_421f99d8_2096::roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__188fa4c8_19_roi_align_kernel_cu_421f99d8_2099::roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__c02656e1_21_ps_roi_pool_kernel_cu_421f99d8_2097::ps_roi_pool_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_forward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__d1018eed_22_ps_roi_align_kernel_cu_421f99d8_2101::ps_roi_align_backward_kernel_impl` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_im2col_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `vision::ops::_GLOBAL__N__0c0c7144_23_deform_conv2d_kernel_cu_421f99d8_2028::deformable_col2im_coord_kernel` | sm_50 | `torchvision/_C.so` |
| `cub::CUB_200700_500_600_700_750_800_860_900_1000_1200_NS::EmptyKernel` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::prob_matrix_v2_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::matrix_merge_kernel_v2 [LogProb]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::prob_space_blank_kernel_v2 [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::init_log_prob_select_kernel [LogProb]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::first_matrix__bitonic_topk_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::first_matrix__bitonic_topk_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::first_matrix__bitonic_topk_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::first_matrix__bitonic_topk_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::first_matrix__bitonic_topk_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::copy_list_len_for_diff_parity_kernel [LogProb]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::bitonic_topk_multi_block_per_batch_kernel [LogProb, FastDivmod]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::bitonic_topk_multi_block_per_batch_kernel [LogProb, FastDivmod]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::bitonic_topk_multi_block_per_batch_kernel [LogProb, FastDivmod]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::bitonic_topk_multi_block_per_batch_kernel [LogProb, FastDivmod]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::bitonic_topk_multi_block_per_batch_kernel [LogProb, FastDivmod]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::topk_reduce_and_copy_list_per_batch_kernel [LogProb, float2]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `cu_ctc::copy_list_len_for_diff_parity_simple_kernel [LogProb]` | sm_50 | `torchaudio/lib/libctc_prefix_decoder.so` |
| `iir_cu_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `iir_cu_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ReduceMax2D` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ReduceMax2D` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeLogProbs` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeLogProbs` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeGradients` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeGradients` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeBetasWrapper` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeAlphasWrapper` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeAlphasBetasCosts` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ComputeAlphasBetasCosts` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ReduceLogSumExpGivenMax2D` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::rnnt::ReduceLogSumExpGivenMax2D` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `torchaudio::alignment::gpu::falign_cuda_step_kernel [GenericPackedTensorAccessor, RestrictPtrTraits]` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
| `cub::CUB_200700_500_600_700_750_800_860_900_1000_1200_NS::EmptyKernel` | sm_50 | `torchaudio/lib/libtorchaudio.so` |
