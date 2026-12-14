/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Shared definitions for the gpu-kernels device probe (G1, G2).
 *
 * Every map is a bpftime GPU array map (BPF_MAP_TYPE_GPU_ARRAY_MAP): one
 * copy in device memory, shared by all GPU threads, updated with atomic adds.
 * Its size does not grow with the grid, unlike a per-thread map, so it works
 * for kernels with millions of threads.
 *
 * The probe records per thread block, from thread (0,0,0) of each block:
 *   - when the block starts and ends (%globaltimer), giving its duration;
 *   - the SM it ran on (%smid).
 * The duration is from the entry to the exit of thread 0. Triton runs the
 * threads of a block in step through barriers, so this is close to the
 * block's own time, but it is not the time of the slowest warp.
 */
#ifndef GPU_KERNELS_H
#define GPU_KERNELS_H

/* Probed kernels. The order is the order of the K_* ids. */
#define K_ATTN2D 0   /* G1: kernel_unified_attention_2d */
#define K_ATTN3D 1   /* G1: kernel_unified_attention_3d */
#define K_CACHE  2   /* G2: reshape_and_cache_kernel_flash */
#define N_KERNELS 3
#define KERNEL_NAMES { "attn2d", "attn3d", "cache" }

/* Counters per kernel, in the stat map at kernel * N_STATS + field. */
#define S_LAUNCHES    0  /* launches (block 0 entered) */
#define S_BLOCKS      1  /* blocks finished */
#define S_BUSY_NS     2  /* sum of block durations, ns */
#define S_LAUNCH_GT   3  /* %globaltimer when block 0 of the last launch entered */
#define S_END_GT      4  /* %globaltimer of a recent block exit (last writer wins) */
#define S_SKIPPED     5  /* block exits without a usable start time */
#define N_STATS 8

/* Block duration histogram: bucket b counts blocks with
 * 2^b <= duration_ns < 2^(b+1). */
#define N_BUCKETS 40

/* Blocks per SM. 256 covers every NVIDIA GPU so far (H100 has 132 SMs,
 * B200 148). */
#define MAX_SM 256

/* Start-time scratch slots per kernel, indexed by the linear block id modulo
 * this number. Blocks that share a slot are N_SLOTS blocks apart in the grid
 * and are not resident at the same time on any GPU so far. */
#define N_SLOTS 16384

#endif
