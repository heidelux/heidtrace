// SPDX-License-Identifier: GPL-2.0
// Device probe prototype: counts thread exits of the vLLM Triton kernels
// (G1 attention, G2 KV cache write). Runs inside the GPU through bpftime
// CUDA attach (eGPU).
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "gpu_kernels.h"
#define BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP 1502
#define PER_THREAD_MAP(name)                                   \
	struct {                                               \
		__uint(type, BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP); \
		__uint(max_entries, 1);                        \
		__type(key, u32);                              \
		__type(value, u64);                            \
	} name SEC(".maps")
PER_THREAD_MAP(attn2d);
PER_THREAD_MAP(attn3d);
PER_THREAD_MAP(cache);

static __always_inline void bump(void *map)
{
	u32 key = 0;
	u64 *cnt = bpf_map_lookup_elem(map, &key);
	if (cnt)
		*cnt += 1;
}

SEC("kretprobe/kernel_unified_attention_2d")
int cuda__attn2d() { bump(&attn2d); return 0; }
SEC("kretprobe/kernel_unified_attention_3d")
int cuda__attn3d() { bump(&attn3d); return 0; }
SEC("kretprobe/reshape_and_cache_kernel_flash")
int cuda__cache() { bump(&cache); return 0; }
char LICENSE[] SEC("license") = "GPL";
