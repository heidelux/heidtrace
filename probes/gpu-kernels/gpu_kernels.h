/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Shared definitions for the gpu-kernels device probe.
 *
 * Every map is a bpftime GPU array map: one copy in device memory, updated
 * with atomic adds by thread (0,0,0) of each block. The probed kernels come
 * from kernels.def.
 */
#ifndef GPU_KERNELS_H
#define GPU_KERNELS_H

enum {
#define K(name, point, kernel) K_##name,
#include "kernels.def"
#undef K
	N_KERNELS
};

/* Counters per kernel, in the stat map at kernel * N_STATS + field. */
#define S_LAUNCHES    0  /* launches (block 0 entered) */
#define S_BLOCKS      1  /* blocks finished */
#define S_BUSY_NS     2  /* sum of block durations, ns */
#define S_LAUNCH_GT   3  /* %globaltimer when block 0 of the last launch entered */
#define S_END_GT      4  /* %globaltimer of a recent block exit */
#define S_SKIPPED     5  /* block exits without a usable start time */
#define S_GRID_SUM    6  /* sum of grid sizes (blocks) over all launches */
#define S_SPANS       7  /* launches whose last block was seen */
#define S_SPAN_NS     8  /* sum of kernel durations: block 0 entry to last block exit */
#define S_GRID        9  /* blocks in the last launch */
#define S_THREADS    10  /* threads per block in the last launch */
#define N_STATS 16

/* Log2 histograms: bucket b counts values with 2^b <= ns < 2^(b+1). */
#define N_BUCKETS 40

/* Blocks per SM. 256 covers every NVIDIA GPU so far. */
#define MAX_SM 256

/* Start-time slots per kernel, indexed by the linear block id modulo this. */
#define N_SLOTS 16384

#endif
