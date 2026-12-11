// SPDX-License-Identifier: GPL-2.0
/*
 * Loader for host_events.bpf.c. Run it under the bpftime syscall server
 * (scripts/run.sh does this).
 *
 * Usage: host_events <libcuda path> [uvloop loop.so path]
 *
 * Attaches every probe whose symbol exists, then prints one CSV row per event
 * to stdout until SIGINT or SIGTERM:
 *
 *   ts_ns,pid,tid,event,flags,a0,a1,a2,a3,str
 *
 * ts_ns is CLOCK_MONOTONIC. The meaning of a0..a3 per event is in
 * host_events.h. Handles and pointers are printed in hex.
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
#include "host_events.h"
#include "host_events.skel.h"

static volatile bool exiting;
static unsigned long long n_events;

static void on_signal(int sig)
{
	(void)sig;
	exiting = true;
}

static const char *event_names[HE_TYPE_MAX] = {
	[HE_LAUNCH] = "launch",
	[HE_LAUNCH_EX] = "launch_ex",
	[HE_GRAPH_LAUNCH] = "graph_launch",
	[HE_STREAM_SYNC_ENTER] = "stream_sync_enter",
	[HE_STREAM_SYNC_EXIT] = "stream_sync_exit",
	[HE_EVENT_SYNC_ENTER] = "event_sync_enter",
	[HE_EVENT_SYNC_EXIT] = "event_sync_exit",
	[HE_CTX_SYNC_ENTER] = "ctx_sync_enter",
	[HE_CTX_SYNC_EXIT] = "ctx_sync_exit",
	[HE_EVENT_RECORD] = "event_record",
	[HE_MEMCPY_HTOD] = "memcpy_htod",
	[HE_MEMCPY_DTOH] = "memcpy_dtoh",
	[HE_MEMCPY_ASYNC] = "memcpy_async",
	[HE_FUNC_NAME] = "func_name",
	[HE_KERNEL_NAME] = "kernel_name",
	[HE_KERNEL_FUNC] = "kernel_func",
	[HE_ACCEPT] = "accept",
	[HE_PEER] = "peer",
	[HE_SEND] = "send",
	[HE_CLOSE] = "close",
};

enum lib { LIB_CUDA, LIB_UV };

struct target {
	enum lib lib;
	const char *symbol;
	bool retprobe;
	struct bpf_program *prog;
};

static int handle_event(void *ctx, void *data, size_t size)
{
	const struct he_event *e = data;
	const char *name;
	char str[HE_STR_LEN + 1];

	(void)ctx;
	if (size < sizeof(*e))
		return 0;
	name = e->type < HE_TYPE_MAX && event_names[e->type] ? event_names[e->type] : "unknown";
	memcpy(str, e->str, HE_STR_LEN);
	str[HE_STR_LEN] = 0;
	for (char *p = str; *p; p++)
		if (*p == ',' || *p == '\n' || *p == '\r')
			*p = ' ';
	printf("%llu,%u,%u,%s,%u,0x%llx,0x%llx,0x%llx,0x%llx,%s\n",
	       (unsigned long long)e->ts, e->pid, e->tid, name, e->flags,
	       (unsigned long long)e->a0, (unsigned long long)e->a1,
	       (unsigned long long)e->a2, (unsigned long long)e->a3, str);
	n_events++;
	return 0;
}

int main(int argc, char **argv)
{
	const char *libcuda = argc > 1 ? argv[1] : "/usr/lib/x86_64-linux-gnu/libcuda.so.1";
	const char *libuv = argc > 2 && argv[2][0] ? argv[2] : NULL;
	struct host_events_bpf *skel;
	struct ring_buffer *rb = NULL;
	int attached = 0, err = 0;

	skel = host_events_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "failed to open and load the BPF skeleton\n");
		return 1;
	}

	struct target targets[] = {
		/* T2 kernel launches */
		{ LIB_CUDA, "cuLaunchKernel", false, skel->progs.on_cu_launch_kernel },
		{ LIB_CUDA, "cuLaunchKernel_ptsz", false, skel->progs.on_cu_launch_kernel_ptsz },
		{ LIB_CUDA, "cuLaunchKernelEx", false, skel->progs.on_cu_launch_kernel_ex },
		{ LIB_CUDA, "cuLaunchKernelEx_ptsz", false, skel->progs.on_cu_launch_kernel_ex_ptsz },
		/* T3 graph launches */
		{ LIB_CUDA, "cuGraphLaunch", false, skel->progs.on_cu_graph_launch },
		{ LIB_CUDA, "cuGraphLaunch_ptsz", false, skel->progs.on_cu_graph_launch_ptsz },
		/* T4 synchronization */
		{ LIB_CUDA, "cuStreamSynchronize", false, skel->progs.on_cu_stream_sync },
		{ LIB_CUDA, "cuStreamSynchronize", true, skel->progs.on_cu_stream_sync_ret },
		{ LIB_CUDA, "cuStreamSynchronize_ptsz", false, skel->progs.on_cu_stream_sync_ptsz },
		{ LIB_CUDA, "cuStreamSynchronize_ptsz", true, skel->progs.on_cu_stream_sync_ret },
		{ LIB_CUDA, "cuEventSynchronize", false, skel->progs.on_cu_event_sync },
		{ LIB_CUDA, "cuEventSynchronize", true, skel->progs.on_cu_event_sync_ret },
		{ LIB_CUDA, "cuCtxSynchronize", false, skel->progs.on_cu_ctx_sync },
		{ LIB_CUDA, "cuCtxSynchronize", true, skel->progs.on_cu_ctx_sync_ret },
		{ LIB_CUDA, "cuEventRecord", false, skel->progs.on_cu_event_record },
		{ LIB_CUDA, "cuEventRecord_ptsz", false, skel->progs.on_cu_event_record_ptsz },
		{ LIB_CUDA, "cuEventRecordWithFlags", false, skel->progs.on_cu_event_record },
		{ LIB_CUDA, "cuEventRecordWithFlags_ptsz", false, skel->progs.on_cu_event_record_ptsz },
		/* T5 memory copies */
		{ LIB_CUDA, "cuMemcpyHtoDAsync_v2", false, skel->progs.on_cu_memcpy_htod },
		{ LIB_CUDA, "cuMemcpyHtoDAsync_v2_ptsz", false, skel->progs.on_cu_memcpy_htod_ptsz },
		{ LIB_CUDA, "cuMemcpyDtoHAsync_v2", false, skel->progs.on_cu_memcpy_dtoh },
		{ LIB_CUDA, "cuMemcpyDtoHAsync_v2_ptsz", false, skel->progs.on_cu_memcpy_dtoh_ptsz },
		{ LIB_CUDA, "cuMemcpyAsync", false, skel->progs.on_cu_memcpy_async },
		{ LIB_CUDA, "cuMemcpyAsync_ptsz", false, skel->progs.on_cu_memcpy_async_ptsz },
		/* kernel names */
		{ LIB_CUDA, "cuModuleGetFunction", false, skel->progs.on_cu_module_get_function },
		{ LIB_CUDA, "cuModuleGetFunction", true, skel->progs.on_cu_module_get_function_ret },
		{ LIB_CUDA, "cuLibraryGetKernel", false, skel->progs.on_cu_library_get_kernel },
		{ LIB_CUDA, "cuLibraryGetKernel", true, skel->progs.on_cu_library_get_kernel_ret },
		{ LIB_CUDA, "cuKernelGetFunction", false, skel->progs.on_cu_kernel_get_function },
		{ LIB_CUDA, "cuKernelGetFunction", true, skel->progs.on_cu_kernel_get_function_ret },
		/* T1 client connections, libuv inside uvloop */
		{ LIB_UV, "uv_accept", false, skel->progs.on_uv_accept },
		{ LIB_UV, "uv_accept", true, skel->progs.on_uv_accept_ret },
		{ LIB_UV, "uv_tcp_getpeername", false, skel->progs.on_uv_getpeername },
		{ LIB_UV, "uv_tcp_getpeername", true, skel->progs.on_uv_getpeername_ret },
		{ LIB_UV, "uv_try_write", false, skel->progs.on_uv_try_write },
		{ LIB_UV, "uv_write", false, skel->progs.on_uv_write },
		{ LIB_UV, "uv_close", false, skel->progs.on_uv_close },
		{ LIB_UV, "__pyx_pw_6uvloop_4loop_8UVStream_5write", false, skel->progs.on_uvstream_write },
	};
	const int n_targets = sizeof(targets) / sizeof(targets[0]);
	struct bpf_link *links[sizeof(targets) / sizeof(targets[0])] = {};

	for (int i = 0; i < n_targets; i++) {
		const char *library = targets[i].lib == LIB_CUDA ? libcuda : libuv;
		if (!library) {
			fprintf(stderr, "skip   %s (no library given)\n", targets[i].symbol);
			continue;
		}
		LIBBPF_OPTS(bpf_uprobe_opts, opts, .func_name = targets[i].symbol,
			    .retprobe = targets[i].retprobe);

		links[i] = bpf_program__attach_uprobe_opts(targets[i].prog, -1, library, 0, &opts);
		if (!links[i]) {
			fprintf(stderr, "skip   %s:%s%s (%s)\n", library, targets[i].symbol,
				targets[i].retprobe ? " (ret)" : "", strerror(errno));
			continue;
		}
		fprintf(stderr, "attach %s:%s%s\n", library, targets[i].symbol,
			targets[i].retprobe ? " (ret)" : "");
		attached++;
	}
	if (attached == 0) {
		fprintf(stderr, "no probe attached\n");
		err = 1;
		goto cleanup;
	}

	rb = ring_buffer__new(bpf_map__fd(skel->maps.events), handle_event, NULL, NULL);
	if (!rb) {
		fprintf(stderr, "failed to create the ring buffer reader\n");
		err = 1;
		goto cleanup;
	}

	printf("ts_ns,pid,tid,event,flags,a0,a1,a2,a3,str\n");
	fflush(stdout);
	fprintf(stderr, "ready: %d probes attached\n", attached);

	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);
	while (!exiting) {
		int n = ring_buffer__poll(rb, 100 /* ms */);

		if (n < 0 && n != -EINTR) {
			fprintf(stderr, "ring buffer poll failed: %d\n", n);
			break;
		}
		/* Write each batch out at once so heidtrace top can follow the file. */
		if (n > 0)
			fflush(stdout);
	}
	/* Drain what is left after the target exited. */
	while (ring_buffer__consume(rb) > 0)
		;
	fflush(stdout);

	{
		uint32_t zero = 0;
		uint64_t dropped = 0;

		bpf_map_lookup_elem(bpf_map__fd(skel->maps.drops), &zero, &dropped);
		fprintf(stderr, "events: %llu written, %llu dropped\n", n_events,
			(unsigned long long)dropped);
	}

cleanup:
	ring_buffer__free(rb);
	for (int i = 0; i < n_targets; i++)
		bpf_link__destroy(links[i]);
	host_events_bpf__destroy(skel);
	return err;
}
