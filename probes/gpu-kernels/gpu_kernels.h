/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Shared definitions for the gpu-kernels device probe (G1, G2).
 *
 * Each counter map is a bpftime per-GPU-thread array
 * (BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP). The loader reads the whole array back
 * with one lookup and sums the per-thread counters.
 */
#ifndef GPU_KERNELS_H
#define GPU_KERNELS_H

/* Upper bound on the number of GPU threads in one kernel launch, and the
 * default when BPFTIME_MAP_GPU_THREAD_COUNT is not set. */
#define GPU_MAX_THREADS          (1024 * 1024)
#define GPU_THREAD_COUNT_DEFAULT 1024

#endif
