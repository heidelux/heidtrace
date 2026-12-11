// SPDX-License-Identifier: GPL-2.0
// Loader: prints the summed per-thread counters every second.
#include <signal.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "gpu_kernels.h"
#include "./.output/gpu_kernels.skel.h"

static volatile int exiting;
static void on_sig(int s) { (void)s; exiting = 1; }
static uint64_t value[GPU_MAX_THREADS];

static void sum_map(const char *name, int fd, uint64_t n)
{
	uint32_t key = 0;
	uint64_t total = 0, threads = 0;
	if (bpf_map_lookup_elem(fd, &key, value)) {
		printf(" %s=err", name);
		return;
	}
	for (uint64_t i = 0; i < n; i++)
		if (value[i]) {
			total += value[i];
			threads++;
		}
	printf(" %s=%lu(threads %lu)", name, total, threads);
}

int main(void)
{
	const char *e = getenv("BPFTIME_MAP_GPU_THREAD_COUNT");
	uint64_t n = e ? strtoull(e, NULL, 10) : GPU_THREAD_COUNT_DEFAULT;
	if (n > GPU_MAX_THREADS)
		n = GPU_MAX_THREADS;
	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);
	struct gpu_kernels_bpf *s = gpu_kernels_bpf__open_and_load();
	if (!s || gpu_kernels_bpf__attach(s)) {
		fprintf(stderr, "load/attach failed\n");
		return 1;
	}
	fprintf(stderr, "ready: gpu_kernels\n");
	while (!exiting) {
		sleep(1);
		printf("%ld", (long)time(NULL));
		sum_map("attn2d", bpf_map__fd(s->maps.attn2d), n);
		sum_map("attn3d", bpf_map__fd(s->maps.attn3d), n);
		sum_map("cache", bpf_map__fd(s->maps.cache), n);
		printf("\n");
		fflush(stdout);
	}
	gpu_kernels_bpf__destroy(s);
	return 0;
}
