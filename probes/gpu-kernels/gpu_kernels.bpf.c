// SPDX-License-Identifier: GPL-2.0
// Device probe for the vLLM Triton kernels (G1 attention, G2 KV cache
// write). Runs inside the GPU through bpftime CUDA attach (eGPU).
//
// For every thread block, thread (0,0,0) records the block's start and end
// on %globaltimer and the SM it ran on. The maps hold launches, finished
// blocks, busy time, a log2 histogram of block durations, and blocks per SM.
// See gpu_kernels.h for the layout.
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
GPU_ARRAY(hist, N_KERNELS * N_BUCKETS);
GPU_ARRAY(sm, N_KERNELS * MAX_SM);
GPU_ARRAY(start, N_KERNELS * N_SLOTS);

/* bpftime GPU helpers (attach/nv_attach_impl/trampoline). */
static const u64 (*bpf_get_globaltimer)(void) = (void *)502;
static const u64 (*bpf_get_block_idx)(u64 *x, u64 *y, u64 *z) = (void *)503;
static const u64 (*bpf_get_thread_idx)(u64 *x, u64 *y, u64 *z) = (void *)505;
static const u64 (*bpf_get_grid_dim)(u64 *x, u64 *y, u64 *z) = (void *)508;
static const u64 (*bpf_get_sm_id)(void) = (void *)509;

static __always_inline void add(void *map, u32 key, u64 v)
{
	u64 *p = bpf_map_lookup_elem(map, &key);
	if (p)
		__atomic_add_fetch(p, v, __ATOMIC_SEQ_CST);
}

static __always_inline void put(void *map, u32 key, u64 v)
{
	u64 *p = bpf_map_lookup_elem(map, &key);
	if (p)
		*p = v;
}

static __always_inline u64 get(void *map, u32 key)
{
	u64 *p = bpf_map_lookup_elem(map, &key);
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

/* Linear id of this block, or -1 when this is not thread (0,0,0). */
static __always_inline long block_of_thread0(void)
{
	u64 tx, ty, tz, bx, by, bz, gx, gy, gz;
	bpf_get_thread_idx(&tx, &ty, &tz);
	if (tx | ty | tz)
		return -1;
	bpf_get_block_idx(&bx, &by, &bz);
	bpf_get_grid_dim(&gx, &gy, &gz);
	return (long)((bz * gy + by) * gx + bx);
}

static __always_inline void on_enter(u32 k)
{
	long b = block_of_thread0();
	if (b < 0)
		return;
	u64 now = bpf_get_globaltimer();
	put(&start, k * N_SLOTS + (u32)((u64)b & (N_SLOTS - 1)), now);
	if (b == 0) {
		add(&stat, k * N_STATS + S_LAUNCHES, 1);
		put(&stat, k * N_STATS + S_LAUNCH_GT, now);
	}
}

static __always_inline void on_exit(u32 k)
{
	long b = block_of_thread0();
	if (b < 0)
		return;
	u64 now = bpf_get_globaltimer();
	u32 slot = k * N_SLOTS + (u32)((u64)b & (N_SLOTS - 1));
	u64 t0 = get(&start, slot);
	u64 smid = bpf_get_sm_id();
	add(&stat, k * N_STATS + S_BLOCKS, 1);
	put(&stat, k * N_STATS + S_END_GT, now);
	if (smid < MAX_SM)
		add(&sm, k * MAX_SM + (u32)smid, 1);
	/* No start, or one from an older launch: count it and move on. */
	if (t0 == 0 || now < t0 || now - t0 > 10000000000ULL) {
		add(&stat, k * N_STATS + S_SKIPPED, 1);
		return;
	}
	u64 d = now - t0;
	add(&stat, k * N_STATS + S_BUSY_NS, d);
	u32 bucket = d ? log2_u64(d) : 0;
	if (bucket >= N_BUCKETS)
		bucket = N_BUCKETS - 1;
	add(&hist, k * N_BUCKETS + bucket, 1);
	put(&start, slot, 0);
}

/* bpftime attaches GPU programs only when their name starts with cuda__. */
#define PROBE(name, kernel, id)                                   \
	SEC("kprobe/" kernel) int cuda__##name##_enter() { on_enter(id); return 0; } \
	SEC("kretprobe/" kernel) int cuda__##name##_exit() { on_exit(id); return 0; }

PROBE(attn2d, "kernel_unified_attention_2d", K_ATTN2D)
PROBE(attn3d, "kernel_unified_attention_3d", K_ATTN3D)
PROBE(cache, "reshape_and_cache_kernel_flash", K_CACHE)

char LICENSE[] SEC("license") = "GPL";
