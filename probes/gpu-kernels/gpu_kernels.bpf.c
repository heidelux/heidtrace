// SPDX-License-Identifier: GPL-2.0
// Device probe for the kernels in kernels.def. Runs inside the GPU through
// bpftime CUDA attach (eGPU).
//
// Thread (0,0,0) of every block records the block's start and end on
// %globaltimer and the SM it ran on. Block 0 also records the grid and block
// size. The block that brings the finished-block count up to the launched
// total is the last one of its launch, so its exit time gives the kernel
// duration. This holds while launches of one kernel do not overlap, which is
// the case on one stream.
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "gpu_kernels.h"

#define BPF_MAP_TYPE_GPU_ARRAY_MAP 1503

#define GPU_ARRAY(name, n)                                \
	struct {                                          \
		__uint(type, BPF_MAP_TYPE_GPU_ARRAY_MAP); \
		__uint(max_entries, n);                   \
		__type(key, u32);                         \
		__type(value, u64);                       \
	} name SEC(".maps")

GPU_ARRAY(stat, N_KERNELS * N_STATS);
GPU_ARRAY(hist, N_KERNELS * N_BUCKETS);  /* block durations */
GPU_ARRAY(khist, N_KERNELS * N_BUCKETS); /* kernel durations */
GPU_ARRAY(sm, N_KERNELS * MAX_SM);
GPU_ARRAY(start, N_KERNELS * N_SLOTS);

/* bpftime GPU helpers (attach/nv_attach_impl). */
static const u64 (*bpf_get_globaltimer)(void) = (void *)502;
static const u64 (*bpf_get_block_idx)(u64 *x, u64 *y, u64 *z) = (void *)503;
static const u64 (*bpf_get_block_dim)(u64 *x, u64 *y, u64 *z) = (void *)504;
static const u64 (*bpf_get_thread_idx)(u64 *x, u64 *y, u64 *z) = (void *)505;
static const u64 (*bpf_get_grid_dim)(u64 *x, u64 *y, u64 *z) = (void *)508;
static const u64 (*bpf_get_sm_id)(void) = (void *)509;

static __always_inline u64 *slot_of(void *map, u32 key)
{
	return bpf_map_lookup_elem(map, &key);
}

static __always_inline void add(void *map, u32 key, u64 v)
{
	u64 *p = slot_of(map, key);
	if (p)
		__atomic_add_fetch(p, v, __ATOMIC_SEQ_CST);
}

/* Add and return the new value (needs -mcpu=v3 for the fetch). */
static __always_inline u64 add_get(void *map, u32 key, u64 v)
{
	u64 *p = slot_of(map, key);
	return p ? __atomic_add_fetch(p, v, __ATOMIC_SEQ_CST) : 0;
}

static __always_inline void put(void *map, u32 key, u64 v)
{
	u64 *p = slot_of(map, key);
	if (p)
		*p = v;
}

static __always_inline u64 get(void *map, u32 key)
{
	u64 *p = slot_of(map, key);
	return p ? *p : 0;
}

/* floor(log2(v)) for v > 0, without loops. */
static __always_inline u32 log2_u64(u64 v)
{
	u32 r = 0;
	if (v >> 32) { v >>= 32; r += 32; }
	if (v >> 16) { v >>= 16; r += 16; }
	if (v >> 8)  { v >>= 8;  r += 8; }
	if (v >> 4)  { v >>= 4;  r += 4; }
	if (v >> 2)  { v >>= 2;  r += 2; }
	if (v >> 1)  { r += 1; }
	return r;
}

static __always_inline void bucket(void *map, u32 k, u64 ns)
{
	u32 b = ns ? log2_u64(ns) : 0;
	if (b >= N_BUCKETS)
		b = N_BUCKETS - 1;
	add(map, k * N_BUCKETS + b, 1);
}

/* Linear id of this block, or -1 when this is not thread (0,0,0). */
static __always_inline long block_of_thread0(u64 *grid)
{
	u64 tx, ty, tz, bx, by, bz, gx, gy, gz;
	bpf_get_thread_idx(&tx, &ty, &tz);
	if (tx | ty | tz)
		return -1;
	bpf_get_block_idx(&bx, &by, &bz);
	bpf_get_grid_dim(&gx, &gy, &gz);
	*grid = gx * gy * gz;
	return (long)((bz * gy + by) * gx + bx);
}

static __always_inline void on_enter(u32 k)
{
	u64 grid;
	long b = block_of_thread0(&grid);
	if (b < 0)
		return;
	u64 now = bpf_get_globaltimer();
	put(&start, k * N_SLOTS + (u32)((u64)b & (N_SLOTS - 1)), now);
	if (b == 0) {
		u64 dx, dy, dz;
		bpf_get_block_dim(&dx, &dy, &dz);
		put(&stat, k * N_STATS + S_LAUNCH_GT, now);
		put(&stat, k * N_STATS + S_GRID, grid);
		put(&stat, k * N_STATS + S_THREADS, dx * dy * dz);
		add(&stat, k * N_STATS + S_GRID_SUM, grid);
		add(&stat, k * N_STATS + S_LAUNCHES, 1);
	}
}

static __always_inline void on_exit(u32 k)
{
	u64 grid;
	long b = block_of_thread0(&grid);
	if (b < 0)
		return;
	u64 now = bpf_get_globaltimer();
	u32 slot = k * N_SLOTS + (u32)((u64)b & (N_SLOTS - 1));
	u64 t0 = get(&start, slot);
	u64 smid = bpf_get_sm_id();
	u64 done = add_get(&stat, k * N_STATS + S_BLOCKS, 1);
	put(&stat, k * N_STATS + S_END_GT, now);
	if (smid < MAX_SM)
		add(&sm, k * MAX_SM + (u32)smid, 1);

	/* The last block of the launch: kernel duration from block 0 entry. */
	if (done == get(&stat, k * N_STATS + S_GRID_SUM)) {
		u64 l0 = get(&stat, k * N_STATS + S_LAUNCH_GT);
		if (l0 && now >= l0 && now - l0 < 10000000000ULL) {
			add(&stat, k * N_STATS + S_SPANS, 1);
			add(&stat, k * N_STATS + S_SPAN_NS, now - l0);
			bucket(&khist, k, now - l0);
		}
	}

	/* No start, or one from an older launch: count it and move on. */
	if (t0 == 0 || now < t0 || now - t0 > 10000000000ULL) {
		add(&stat, k * N_STATS + S_SKIPPED, 1);
		return;
	}
	add(&stat, k * N_STATS + S_BUSY_NS, now - t0);
	bucket(&hist, k, now - t0);
	put(&start, slot, 0);
}

/* bpftime attaches GPU programs only when their name starts with cuda__. */
#define K(name, point, kernel)                                                       \
	SEC("kprobe/" kernel) int cuda__##name##_enter() { on_enter(K_##name); return 0; } \
	SEC("kretprobe/" kernel) int cuda__##name##_exit() { on_exit(K_##name); return 0; }
#include "kernels.def"
#undef K

char LICENSE[] SEC("license") = "GPL";
