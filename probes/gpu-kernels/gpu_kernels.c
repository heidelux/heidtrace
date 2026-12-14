// SPDX-License-Identifier: GPL-2.0
// Loader for the gpu-kernels device probe. Once per --interval (default 1 s)
// it reads the GPU maps and prints one line per kernel to stdout:
//
//   gk mono=<ns> real=<ns> k=<kernel> launches=<n> blocks=<n> busy_ns=<n>
//      skipped=<n> launch_gt=<ns> end_gt=<ns> hist=<b>:<n>,... sm=<id>:<n>,...
//
// Every number is cumulative since the probe started; heidtrace takes the
// differences. mono is the host CLOCK_MONOTONIC (the trace clock) and real
// the host CLOCK_REALTIME at the time of the read. launch_gt and end_gt are
// GPU %globaltimer values, which the driver keeps close to CLOCK_REALTIME, so
// real ties them to the trace clock. hist and sm list only non-zero entries.
#include <signal.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "gpu_kernels.h"
#include "./.output/gpu_kernels.skel.h"

static volatile int exiting;
static void on_sig(int s) { (void)s; exiting = 1; }

static uint64_t clock_ns(clockid_t id)
{
	struct timespec ts;
	clock_gettime(id, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t read_u64(int fd, uint32_t key)
{
	uint64_t v = 0;
	if (bpf_map_lookup_elem(fd, &key, &v))
		return 0;
	return v;
}

/* Print key:value pairs of the non-zero entries in [base, base + n). */
static void print_list(const char *name, int fd, uint32_t base, uint32_t n)
{
	int first = 1;
	printf(" %s=", name);
	for (uint32_t i = 0; i < n; i++) {
		uint64_t v = read_u64(fd, base + i);
		if (!v)
			continue;
		printf("%s%u:%lu", first ? "" : ",", i, (unsigned long)v);
		first = 0;
	}
	if (first)
		printf("-");
}

int main(int argc, char **argv)
{
	static const char *names[N_KERNELS] = KERNEL_NAMES;
	double interval = 1.0;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--interval") && i + 1 < argc)
			interval = atof(argv[++i]);
	}
	if (interval < 0.1)
		interval = 0.1;

	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);
	struct gpu_kernels_bpf *s = gpu_kernels_bpf__open_and_load();
	if (!s || gpu_kernels_bpf__attach(s)) {
		fprintf(stderr, "load/attach failed\n");
		return 1;
	}
	int stat = bpf_map__fd(s->maps.stat);
	int hist = bpf_map__fd(s->maps.hist);
	int sm = bpf_map__fd(s->maps.sm);
	fprintf(stderr, "ready: gpu_kernels (%d kernels, every %.1f s)\n", N_KERNELS, interval);
	printf("gk-format 2\n");
	fflush(stdout);

	struct timespec pause = {
		.tv_sec = (time_t)interval,
		.tv_nsec = (long)((interval - (time_t)interval) * 1e9),
	};
	while (!exiting) {
		nanosleep(&pause, NULL);
		uint64_t mono = clock_ns(CLOCK_MONOTONIC);
		uint64_t real = clock_ns(CLOCK_REALTIME);
		for (uint32_t k = 0; k < N_KERNELS; k++) {
			uint32_t b = k * N_STATS;
			printf("gk mono=%lu real=%lu k=%s launches=%lu blocks=%lu busy_ns=%lu skipped=%lu launch_gt=%lu end_gt=%lu",
			       (unsigned long)mono, (unsigned long)real, names[k],
			       (unsigned long)read_u64(stat, b + S_LAUNCHES),
			       (unsigned long)read_u64(stat, b + S_BLOCKS),
			       (unsigned long)read_u64(stat, b + S_BUSY_NS),
			       (unsigned long)read_u64(stat, b + S_SKIPPED),
			       (unsigned long)read_u64(stat, b + S_LAUNCH_GT),
			       (unsigned long)read_u64(stat, b + S_END_GT));
			print_list("hist", hist, k * N_BUCKETS, N_BUCKETS);
			print_list("sm", sm, k * MAX_SM, MAX_SM);
			printf("\n");
		}
		fflush(stdout);
	}
	gpu_kernels_bpf__destroy(s);
	return 0;
}
