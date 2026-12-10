// SPDX-License-Identifier: GPL-2.0
/*
 * Host-side event tracer for LLM inference servers.
 *
 * Every probed call becomes one timestamped event in a ring buffer:
 *   libcuda  kernel and graph launches, synchronization, event records,
 *            memory copies, and the calls that give kernels their names;
 *   libuv    accepted client connections and the bytes sent on them, through
 *            the libuv copy inside uvloop that the vLLM API server uses.
 *
 * Global data is avoided because bpftime examples build with
 * BPF_NO_GLOBAL_DATA. Arguments that are only known at return time are
 * kept in a per-thread map between the uprobe and the uretprobe.
 */
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "host_events.h"

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 32 * 1024 * 1024);
} events SEC(".maps");

/* Index 0: events dropped because the ring buffer was full. */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u64);
} drops SEC(".maps");

/* Saved arguments, keyed by (thread id << 8) | saved-call kind. */
struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 16384);
	__type(key, u64);
	__type(value, struct he_saved);
} saved SEC(".maps");

/* Client connections accepted by the traced process. */
struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 16384);
	__type(key, struct he_conn_key);
	__type(value, u8);
} conns SEC(".maps");

enum saved_kind {
	SAVE_MODULE_GET_FUNCTION = 1,
	SAVE_LIBRARY_GET_KERNEL = 2,
	SAVE_KERNEL_GET_FUNCTION = 3,
	SAVE_ACCEPT = 4,
	SAVE_GETPEERNAME = 5,
};

static __always_inline u64 saved_key(u32 kind)
{
	return ((bpf_get_current_pid_tgid() & 0xffffffffULL) << 8) | kind;
}

static __always_inline struct he_event *new_event(u16 type, u16 flags)
{
	struct he_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	u64 id;

	if (!e) {
		u32 zero = 0;
		u64 *n = bpf_map_lookup_elem(&drops, &zero);
		if (n) {
			u64 updated = *n + 1;
			bpf_map_update_elem(&drops, &zero, &updated, BPF_ANY);
		}
		return NULL;
	}
	id = bpf_get_current_pid_tgid();
	e->ts = bpf_ktime_get_ns();
	e->pid = id >> 32;
	e->tid = (u32)id;
	e->type = type;
	e->flags = flags;
	e->pad = 0;
	e->a0 = 0;
	e->a1 = 0;
	e->a2 = 0;
	e->a3 = 0;
	e->str[0] = 0;
	return e;
}

static __always_inline int emit4(u16 type, u16 flags, u64 a0, u64 a1, u64 a2, u64 a3)
{
	struct he_event *e = new_event(type, flags);

	if (!e)
		return 0;
	e->a0 = a0;
	e->a1 = a1;
	e->a2 = a2;
	e->a3 = a3;
	bpf_ringbuf_submit(e, 0);
	return 0;
}

/* ---------------------------------------------------------------- libcuda */

/* CUresult cuLaunchKernel(CUfunction f, gx, gy, gz, bx, by, bz, shmem, stream, params, extra) */
static __always_inline int on_launch(struct pt_regs *ctx, u16 flags)
{
	u64 f = PT_REGS_PARM1(ctx);
	u64 gx = (u32)PT_REGS_PARM2(ctx), gy = (u32)PT_REGS_PARM3(ctx);
	u64 gz = (u32)PT_REGS_PARM4(ctx);
	u64 bx = (u32)PT_REGS_PARM5(ctx);
	u64 by = (u32)PT_REGS_PARM6(ctx);

	return emit4(HE_LAUNCH, flags, f, gx | (gy << 32), gz, bx | (by << 32));
}

SEC("uprobe") int on_cu_launch_kernel(struct pt_regs *ctx) { return on_launch(ctx, 0); }
SEC("uprobe") int on_cu_launch_kernel_ptsz(struct pt_regs *ctx) { return on_launch(ctx, HE_FLAG_PTSZ); }

/* CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **params, void **extra)
 * CUlaunchConfig starts with gridDimX..Z, blockDimX..Z, sharedMemBytes (7 x u32),
 * then hStream at offset 32. */
static __always_inline int on_launch_ex(struct pt_regs *ctx, u16 flags)
{
	u32 dims[8] = {};
	u64 stream = 0;
	u64 cfg = PT_REGS_PARM1(ctx);
	u64 f = PT_REGS_PARM2(ctx);

	if (cfg) {
		bpf_probe_read_user(dims, sizeof(dims), (void *)cfg);
		bpf_probe_read_user(&stream, sizeof(stream), (void *)(cfg + 32));
	}
	return emit4(HE_LAUNCH_EX, flags, f, (u64)dims[0] | ((u64)dims[1] << 32),
		     (u64)dims[2] | ((u64)dims[3] << 32), stream);
}

SEC("uprobe") int on_cu_launch_kernel_ex(struct pt_regs *ctx) { return on_launch_ex(ctx, 0); }
SEC("uprobe") int on_cu_launch_kernel_ex_ptsz(struct pt_regs *ctx) { return on_launch_ex(ctx, HE_FLAG_PTSZ); }

/* CUresult cuGraphLaunch(CUgraphExec exec, CUstream stream) */
SEC("uprobe") int on_cu_graph_launch(struct pt_regs *ctx)
{
	return emit4(HE_GRAPH_LAUNCH, 0, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0, 0);
}
SEC("uprobe") int on_cu_graph_launch_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_GRAPH_LAUNCH, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0, 0);
}

/* Synchronization: one event on entry, one on return. */
SEC("uprobe") int on_cu_stream_sync(struct pt_regs *ctx)
{
	return emit4(HE_STREAM_SYNC_ENTER, 0, PT_REGS_PARM1(ctx), 0, 0, 0);
}
SEC("uprobe") int on_cu_stream_sync_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_STREAM_SYNC_ENTER, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), 0, 0, 0);
}
SEC("uretprobe") int on_cu_stream_sync_ret(struct pt_regs *ctx)
{
	return emit4(HE_STREAM_SYNC_EXIT, 0, PT_REGS_RC(ctx), 0, 0, 0);
}
SEC("uprobe") int on_cu_event_sync(struct pt_regs *ctx)
{
	return emit4(HE_EVENT_SYNC_ENTER, 0, PT_REGS_PARM1(ctx), 0, 0, 0);
}
SEC("uretprobe") int on_cu_event_sync_ret(struct pt_regs *ctx)
{
	return emit4(HE_EVENT_SYNC_EXIT, 0, PT_REGS_RC(ctx), 0, 0, 0);
}
SEC("uprobe") int on_cu_ctx_sync(struct pt_regs *ctx)
{
	return emit4(HE_CTX_SYNC_ENTER, 0, 0, 0, 0, 0);
}
SEC("uretprobe") int on_cu_ctx_sync_ret(struct pt_regs *ctx)
{
	return emit4(HE_CTX_SYNC_EXIT, 0, PT_REGS_RC(ctx), 0, 0, 0);
}

/* CUresult cuEventRecord(CUevent event, CUstream stream), also ...WithFlags */
SEC("uprobe") int on_cu_event_record(struct pt_regs *ctx)
{
	return emit4(HE_EVENT_RECORD, 0, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0, 0);
}
SEC("uprobe") int on_cu_event_record_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_EVENT_RECORD, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0, 0);
}

/* cuMemcpyHtoDAsync_v2(dst, src, bytes, stream) and cuMemcpyDtoHAsync_v2(dst, src, bytes, stream) */
SEC("uprobe") int on_cu_memcpy_htod(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_HTOD, 0, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx), 0);
}
SEC("uprobe") int on_cu_memcpy_htod_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_HTOD, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx), 0);
}
SEC("uprobe") int on_cu_memcpy_dtoh(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_DTOH, 0, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx), 0);
}
SEC("uprobe") int on_cu_memcpy_dtoh_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_DTOH, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx), 0);
}
/* cuMemcpyAsync(dst, src, bytes, stream): direction is not known from the arguments */
SEC("uprobe") int on_cu_memcpy_async(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_ASYNC, 0, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx));
}
SEC("uprobe") int on_cu_memcpy_async_ptsz(struct pt_regs *ctx)
{
	return emit4(HE_MEMCPY_ASYNC, HE_FLAG_PTSZ, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), PT_REGS_PARM3(ctx), PT_REGS_PARM4(ctx));
}

/* Kernel names. Both calls return a handle through their first argument
 * and take the name as the third argument. */
static __always_inline int save_args(u32 kind, u64 p0, u64 p1, u64 p2)
{
	struct he_saved s = { .p0 = p0, .p1 = p1, .p2 = p2 };
	u64 key = saved_key(kind);

	bpf_map_update_elem(&saved, &key, &s, BPF_ANY);
	return 0;
}

static __always_inline int emit_named_handle(struct pt_regs *ctx, u32 kind, u16 type)
{
	u64 key = saved_key(kind);
	struct he_saved *s = bpf_map_lookup_elem(&saved, &key);
	struct he_event *e;
	u64 handle = 0;

	if (!s)
		return 0;
	if (PT_REGS_RC(ctx) == 0 && s->p0) {
		bpf_probe_read_user(&handle, sizeof(handle), (void *)s->p0);
		e = new_event(type, 0);
		if (e) {
			e->a0 = handle;
			if (s->p1)
				bpf_probe_read_str(e->str, sizeof(e->str), (void *)s->p1);
			bpf_ringbuf_submit(e, 0);
		}
	}
	bpf_map_delete_elem(&saved, &key);
	return 0;
}

/* CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) */
SEC("uprobe") int on_cu_module_get_function(struct pt_regs *ctx)
{
	return save_args(SAVE_MODULE_GET_FUNCTION, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), 0);
}
SEC("uretprobe") int on_cu_module_get_function_ret(struct pt_regs *ctx)
{
	return emit_named_handle(ctx, SAVE_MODULE_GET_FUNCTION, HE_FUNC_NAME);
}

/* CUresult cuLibraryGetKernel(CUkernel *pKernel, CUlibrary library, const char *name) */
SEC("uprobe") int on_cu_library_get_kernel(struct pt_regs *ctx)
{
	return save_args(SAVE_LIBRARY_GET_KERNEL, PT_REGS_PARM1(ctx), PT_REGS_PARM3(ctx), 0);
}
SEC("uretprobe") int on_cu_library_get_kernel_ret(struct pt_regs *ctx)
{
	return emit_named_handle(ctx, SAVE_LIBRARY_GET_KERNEL, HE_KERNEL_NAME);
}

/* CUresult cuKernelGetFunction(CUfunction *pFunc, CUkernel kernel) */
SEC("uprobe") int on_cu_kernel_get_function(struct pt_regs *ctx)
{
	return save_args(SAVE_KERNEL_GET_FUNCTION, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0);
}
SEC("uretprobe") int on_cu_kernel_get_function_ret(struct pt_regs *ctx)
{
	u64 key = saved_key(SAVE_KERNEL_GET_FUNCTION);
	struct he_saved *s = bpf_map_lookup_elem(&saved, &key);
	u64 func = 0;

	if (!s)
		return 0;
	if (PT_REGS_RC(ctx) == 0 && s->p0) {
		bpf_probe_read_user(&func, sizeof(func), (void *)s->p0);
		emit4(HE_KERNEL_FUNC, 0, s->p1, func, 0, 0);
	}
	bpf_map_delete_elem(&saved, &key);
	return 0;
}

/* ------------------------------------------------------------------ libuv */
/* The vLLM API server runs on uvloop, which carries its own libuv and exports
 * its symbols. uprobes on the system libc did not fire under the bpftime
 * agent (see docs/known-issues.md), so client connections are followed
 * through libuv stream handles instead of file descriptors. */

static __always_inline bool is_conn(u64 handle)
{
	struct he_conn_key k = { .pid = bpf_get_current_pid_tgid() >> 32, .handle = handle };

	return bpf_map_lookup_elem(&conns, &k) != NULL;
}

/* int uv_accept(uv_stream_t *server, uv_stream_t *client) */
SEC("uprobe") int on_uv_accept(struct pt_regs *ctx)
{
	return save_args(SAVE_ACCEPT, PT_REGS_PARM2(ctx), PT_REGS_PARM1(ctx), 0);
}
SEC("uretprobe") int on_uv_accept_ret(struct pt_regs *ctx)
{
	u64 key = saved_key(SAVE_ACCEPT);
	struct he_saved *s = bpf_map_lookup_elem(&saved, &key);

	if (!s)
		return 0;
	if ((int)PT_REGS_RC(ctx) == 0 && s->p0) {
		u32 pid = bpf_get_current_pid_tgid() >> 32;
		struct he_conn_key k = { .pid = pid, .handle = s->p0 };
		u64 obj = 0;
		u8 one = 1;

		bpf_map_update_elem(&conns, &k, &one, BPF_ANY);
		/* uvloop stores its UVStream object in handle->data (offset 0). */
		bpf_probe_read_user(&obj, sizeof(obj), (void *)s->p0);
		if (obj) {
			struct he_conn_key ko = { .pid = pid, .handle = obj };

			bpf_map_update_elem(&conns, &ko, &one, BPF_ANY);
		}
		emit4(HE_ACCEPT, 0, s->p0, s->p1, obj, 0);
	}
	bpf_map_delete_elem(&saved, &key);
	return 0;
}

/* int uv_tcp_getpeername(const uv_tcp_t *handle, struct sockaddr *name, int *namelen) */
SEC("uprobe") int on_uv_getpeername(struct pt_regs *ctx)
{
	return save_args(SAVE_GETPEERNAME, PT_REGS_PARM1(ctx), PT_REGS_PARM2(ctx), 0);
}
SEC("uretprobe") int on_uv_getpeername_ret(struct pt_regs *ctx)
{
	u64 key = saved_key(SAVE_GETPEERNAME);
	struct he_saved *s = bpf_map_lookup_elem(&saved, &key);

	if (!s)
		return 0;
	if ((int)PT_REGS_RC(ctx) == 0 && s->p1 && is_conn(s->p0)) {
		u16 family = 0;
		u8 port[2] = {};

		bpf_probe_read_user(&family, sizeof(family), (void *)s->p1);
		bpf_probe_read_user(port, sizeof(port), (void *)(s->p1 + 2));
		emit4(HE_PEER, 0, s->p0, ((u64)port[0] << 8) | port[1], family, 0);
	}
	bpf_map_delete_elem(&saved, &key);
	return 0;
}

#define MAX_BUFS 8

/* uv_buf_t is { char *base; size_t len; } */
static __always_inline u64 buf_bytes(u64 bufs, u64 nbufs)
{
	u64 total = 0;

#pragma unroll
	for (int i = 0; i < MAX_BUFS; i++) {
		u64 len = 0;

		if ((u64)i >= nbufs)
			break;
		bpf_probe_read_user(&len, sizeof(len), (void *)(bufs + i * 16 + 8));
		total += len;
	}
	return total;
}

/* int uv_try_write(uv_stream_t *handle, const uv_buf_t bufs[], unsigned int nbufs) */
SEC("uprobe") int on_uv_try_write(struct pt_regs *ctx)
{
	u64 handle = PT_REGS_PARM1(ctx);

	if (!is_conn(handle))
		return 0;
	return emit4(HE_SEND, 0, handle, buf_bytes(PT_REGS_PARM2(ctx), (u32)PT_REGS_PARM3(ctx)),
		     SEND_UV_TRY_WRITE, 0);
}

/* int uv_write(uv_write_t *req, uv_stream_t *handle, const uv_buf_t bufs[], unsigned int nbufs, uv_write_cb cb) */
SEC("uprobe") int on_uv_write(struct pt_regs *ctx)
{
	u64 handle = PT_REGS_PARM2(ctx);

	if (!is_conn(handle))
		return 0;
	return emit4(HE_SEND, 0, handle, buf_bytes(PT_REGS_PARM3(ctx), (u32)PT_REGS_PARM4(ctx)),
		     SEND_UV_WRITE, 0);
}

/* uvloop UVStream.write(self, data), the Python-level transport.write.
 * uvloop writes small buffers with write(2) through libc first, and uprobes
 * on libc did not fire under the agent, so the call is taken one level
 * higher. The Cython wrapper uses the FASTCALL convention
 * (self, args, nargs, kwnames), so data is args[0]. data is a bytes object;
 * its ob_size field is at offset 16. */
SEC("uprobe") int on_uvstream_write(struct pt_regs *ctx)
{
	u64 self = PT_REGS_PARM1(ctx), args = PT_REGS_PARM2(ctx);
	u64 nargs = PT_REGS_PARM3(ctx);
	u64 data = 0, size = 0;

	if (!is_conn(self))
		return 0;
	if (args && nargs == 1)
		bpf_probe_read_user(&data, sizeof(data), (void *)args);
	if (data)
		bpf_probe_read_user(&size, sizeof(size), (void *)(data + 16));
	return emit4(HE_SEND, 0, self, size, SEND_STREAM_WRITE, nargs);
}

/* void uv_close(uv_handle_t *handle, uv_close_cb close_cb) */
SEC("uprobe") int on_uv_close(struct pt_regs *ctx)
{
	struct he_conn_key k = { .pid = bpf_get_current_pid_tgid() >> 32,
				 .handle = PT_REGS_PARM1(ctx) };

	if (bpf_map_lookup_elem(&conns, &k) == NULL)
		return 0;
	bpf_map_delete_elem(&conns, &k);
	return emit4(HE_CLOSE, 0, k.handle, 0, 0, 0);
}

char LICENSE[] SEC("license") = "GPL";
