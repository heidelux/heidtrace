// SPDX-License-Identifier: GPL-2.0
// Loader for the gpu-kernels device probe. It prints a header, one
// `gk-kernel` line per probed kernel, then once per --interval (default 1 s)
// one `gk` line per kernel with cumulative counters:
//
//   gk-format 3
//   gk-kernel k=<short> point=<G1> name=<kernel>
//   gk mono=<ns> real=<ns> k=<short> launches= blocks= busy_ns= skipped=
//      launch_gt= end_gt= spans= span_ns= grid= threads=
//      hist=<b>:<n>,... khist=<b>:<n>,... sm=<id>:<n>,...
//
// mono and real are the host CLOCK_MONOTONIC and CLOCK_REALTIME at the read;
// launch_gt and end_gt are GPU %globaltimer values. hist (blocks), khist
// (kernels), and sm list only non-zero entries. heidtrace top reads this.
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

static const struct {
	const char *name, *point, *kernel;
} kernels[N_KERNELS] = {
#define K(name, point, kernel) { #name, #point, kernel },
#include "kernels.def"
#undef K
};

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
	static const char *fields[] = {
		[S_LAUNCHES] = "launches", [S_BLOCKS] = "blocks", [S_BUSY_NS] = "busy_ns",
		[S_SKIPPED] = "skipped", [S_LAUNCH_GT] = "launch_gt", [S_END_GT] = "end_gt",
		[S_SPANS] = "spans", [S_SPAN_NS] = "span_ns", [S_GRID] = "grid",
		[S_THREADS] = "threads",
	};
	static const int order[] = { S_LAUNCHES, S_BLOCKS, S_BUSY_NS, S_SKIPPED, S_LAUNCH_GT,
				     S_END_GT, S_SPANS, S_SPAN_NS, S_GRID, S_THREADS };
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
	int khist = bpf_map__fd(s->maps.khist);
	int sm = bpf_map__fd(s->maps.sm);
	fprintf(stderr, "ready: gpu_kernels (%d kernels, every %.1f s)\n", N_KERNELS, interval);
	printf("gk-format 3\n");
	for (int k = 0; k < N_KERNELS; k++)
		printf("gk-kernel k=%s point=%s name=%s\n", kernels[k].name, kernels[k].point,
		       kernels[k].kernel);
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
			printf("gk mono=%lu real=%lu k=%s", (unsigned long)mono, (unsigned long)real,
			       kernels[k].name);
			for (size_t i = 0; i < sizeof(order) / sizeof(order[0]); i++)
				printf(" %s=%lu", fields[order[i]],
				       (unsigned long)read_u64(stat, k * N_STATS + order[i]));
			print_list("hist", hist, k * N_BUCKETS, N_BUCKETS);
			print_list("khist", khist, k * N_BUCKETS, N_BUCKETS);
			print_list("sm", sm, k * MAX_SM, MAX_SM);
			printf("\n");
		}
		fflush(stdout);
	}
	gpu_kernels_bpf__destroy(s);
	return 0;
}
