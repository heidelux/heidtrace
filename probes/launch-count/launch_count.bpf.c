// SPDX-License-Identifier: GPL-2.0
/*
 * Count CUDA launch calls per process.
 *
 * Driver API (libcuda): cuLaunchKernel, cuLaunchKernelEx, cuGraphLaunch and
 * their per-thread-stream (_ptsz) variants.
 * Runtime API (libcudart, optional): cudaLaunchKernel, cudaLaunchKernelExC,
 * cudaGraphLaunch.
 *
 * Global data is avoided because bpftime examples build with
 * BPF_NO_GLOBAL_DATA, so each function gets its own small program.
 * The read-modify-write update can undercount if two threads of one process
 * launch at exactly the same time; the CUPTI comparison will show this.
 */
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "launch_count.h"

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 4096);
	__type(key, struct launch_key);
	__type(value, u64);
} launch_calls SEC(".maps");

static __always_inline int count_call(u32 api)
{
	struct launch_key key = {};
	u64 one = 1;
	u64 *count;

	key.pid = bpf_get_current_pid_tgid() >> 32;
	key.api = api;

	count = bpf_map_lookup_elem(&launch_calls, &key);
	if (count) {
		u64 updated = *count + 1;
		bpf_map_update_elem(&launch_calls, &key, &updated, BPF_EXIST);
	} else {
		bpf_map_update_elem(&launch_calls, &key, &one, BPF_NOEXIST);
	}
	return 0;
}

#define LAUNCH_PROBE(fn, api)                                                  \
	SEC("uprobe")                                                          \
	int fn(struct pt_regs *ctx)                                            \
	{                                                                      \
		return count_call(api);                                        \
	}

LAUNCH_PROBE(on_cu_launch_kernel, API_CU_LAUNCH_KERNEL)
LAUNCH_PROBE(on_cu_launch_kernel_ptsz, API_CU_LAUNCH_KERNEL_PTSZ)
LAUNCH_PROBE(on_cu_launch_kernel_ex, API_CU_LAUNCH_KERNEL_EX)
LAUNCH_PROBE(on_cu_launch_kernel_ex_ptsz, API_CU_LAUNCH_KERNEL_EX_PTSZ)
LAUNCH_PROBE(on_cu_graph_launch, API_CU_GRAPH_LAUNCH)
LAUNCH_PROBE(on_cu_graph_launch_ptsz, API_CU_GRAPH_LAUNCH_PTSZ)
LAUNCH_PROBE(on_cuda_launch_kernel, API_CUDA_LAUNCH_KERNEL)
LAUNCH_PROBE(on_cuda_launch_kernel_exc, API_CUDA_LAUNCH_KERNEL_EXC)
LAUNCH_PROBE(on_cuda_graph_launch, API_CUDA_GRAPH_LAUNCH)

char LICENSE[] SEC("license") = "GPL";
