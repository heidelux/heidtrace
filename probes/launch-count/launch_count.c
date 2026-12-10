// SPDX-License-Identifier: GPL-2.0
/*
 * Loader for launch_count.bpf.c. Run it under the bpftime syscall server.
 *
 * Usage: launch_count <libcuda path> [libcudart path]
 *
 * Attaches every probe whose symbol exists, waits for SIGINT or SIGTERM,
 * then prints one CSV row per (pid, function) to stdout.
 */
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <linux/types.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include "launch_count.h"
#include "launch_count.skel.h"

static volatile bool exiting;

static void on_signal(int sig)
{
	(void)sig;
	exiting = true;
}

static const char *api_names[API_COUNT] = {
	[API_CU_LAUNCH_KERNEL] = "cuLaunchKernel",
	[API_CU_LAUNCH_KERNEL_PTSZ] = "cuLaunchKernel_ptsz",
	[API_CU_LAUNCH_KERNEL_EX] = "cuLaunchKernelEx",
	[API_CU_LAUNCH_KERNEL_EX_PTSZ] = "cuLaunchKernelEx_ptsz",
	[API_CU_GRAPH_LAUNCH] = "cuGraphLaunch",
	[API_CU_GRAPH_LAUNCH_PTSZ] = "cuGraphLaunch_ptsz",
	[API_CUDA_LAUNCH_KERNEL] = "cudaLaunchKernel",
	[API_CUDA_LAUNCH_KERNEL_EXC] = "cudaLaunchKernelExC",
	[API_CUDA_GRAPH_LAUNCH] = "cudaGraphLaunch",
};

struct target {
	enum launch_api api;
	bool runtime; /* true: libcudart, false: libcuda */
	struct bpf_program *prog;
};

static int attach_one(struct target *t, const char *library,
		      struct bpf_link **link)
{
	LIBBPF_OPTS(bpf_uprobe_opts, opts, .func_name = api_names[t->api],
		    .retprobe = false);

	*link = bpf_program__attach_uprobe_opts(t->prog, -1, library, 0, &opts);
	if (!*link) {
		fprintf(stderr, "skip   %s:%s (%s)\n", library, api_names[t->api],
			strerror(errno));
		return -1;
	}
	fprintf(stderr, "attach %s:%s\n", library, api_names[t->api]);
	return 0;
}

static int print_counts(int map_fd)
{
	struct launch_key key, *prev = NULL;
	uint64_t value;

	printf("pid,function,calls\n");
	while (bpf_map_get_next_key(map_fd, prev, &key) == 0) {
		if (bpf_map_lookup_elem(map_fd, &key, &value) != 0)
			return -errno;
		printf("%u,%s,%llu\n", key.pid,
		       key.api < API_COUNT ? api_names[key.api] : "unknown",
		       (unsigned long long)value);
		prev = &key;
	}
	fflush(stdout);
	return 0;
}

int main(int argc, char **argv)
{
	const char *libcuda = argc > 1 ? argv[1] : "/usr/lib/x86_64-linux-gnu/libcuda.so.1";
	const char *libcudart = argc > 2 ? argv[2] : NULL;
	struct launch_count_bpf *skel;
	struct bpf_link *links[API_COUNT] = {};
	int attached = 0, err = 0;

	skel = launch_count_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "failed to open and load the BPF skeleton\n");
		return 1;
	}

	struct target targets[API_COUNT] = {
		{ API_CU_LAUNCH_KERNEL, false, skel->progs.on_cu_launch_kernel },
		{ API_CU_LAUNCH_KERNEL_PTSZ, false, skel->progs.on_cu_launch_kernel_ptsz },
		{ API_CU_LAUNCH_KERNEL_EX, false, skel->progs.on_cu_launch_kernel_ex },
		{ API_CU_LAUNCH_KERNEL_EX_PTSZ, false, skel->progs.on_cu_launch_kernel_ex_ptsz },
		{ API_CU_GRAPH_LAUNCH, false, skel->progs.on_cu_graph_launch },
		{ API_CU_GRAPH_LAUNCH_PTSZ, false, skel->progs.on_cu_graph_launch_ptsz },
		{ API_CUDA_LAUNCH_KERNEL, true, skel->progs.on_cuda_launch_kernel },
		{ API_CUDA_LAUNCH_KERNEL_EXC, true, skel->progs.on_cuda_launch_kernel_exc },
		{ API_CUDA_GRAPH_LAUNCH, true, skel->progs.on_cuda_graph_launch },
	};

	for (int i = 0; i < API_COUNT; i++) {
		const char *library = targets[i].runtime ? libcudart : libcuda;

		if (!library)
			continue;
		if (attach_one(&targets[i], library, &links[i]) == 0)
			attached++;
	}
	if (attached == 0) {
		fprintf(stderr, "no probe attached\n");
		err = 1;
		goto cleanup;
	}
	fprintf(stderr, "ready: %d probes attached\n", attached);

	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);
	while (!exiting)
		sleep(1);

	err = print_counts(bpf_map__fd(skel->maps.launch_calls));

cleanup:
	for (int i = 0; i < API_COUNT; i++)
		bpf_link__destroy(links[i]);
	launch_count_bpf__destroy(skel);
	return err < 0 ? -err : err;
}
