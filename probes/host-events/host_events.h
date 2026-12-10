/* Shared definitions for the host-events probe. */
#ifndef HOST_EVENTS_H
#define HOST_EVENTS_H

#define HE_STR_LEN 64

/*
 * One id per event type. Keep in sync with event_names in host_events.c and
 * with docs/events.md.
 *
 * The observation points of the design map to these events:
 *   T1 token send       HE_ACCEPT, HE_PEER, HE_SEND, HE_CLOSE (libuv inside uvloop,
 *                       API server)
 *   T2 kernel launch    HE_LAUNCH, HE_LAUNCH_EX, plus the name events
 *   T3 graph launch     HE_GRAPH_LAUNCH
 *   T4 synchronization  HE_*_SYNC_ENTER / HE_*_SYNC_EXIT, HE_EVENT_RECORD
 *   T5 input copy       HE_MEMCPY_HTOD (and the other copies for context)
 */
enum he_type {
	HE_LAUNCH = 1,          /* a0 function, a1 grid x|y<<32, a2 grid z, a3 block x|y<<32 */
	HE_LAUNCH_EX = 2,       /* a0 function, a1 grid x|y<<32, a2 grid z|block x<<32, a3 stream */
	HE_GRAPH_LAUNCH = 3,    /* a0 graph exec, a1 stream */
	HE_STREAM_SYNC_ENTER = 4, /* a0 stream */
	HE_STREAM_SYNC_EXIT = 5,  /* a0 return code */
	HE_EVENT_SYNC_ENTER = 6,  /* a0 event */
	HE_EVENT_SYNC_EXIT = 7,   /* a0 return code */
	HE_CTX_SYNC_ENTER = 8,
	HE_CTX_SYNC_EXIT = 9,     /* a0 return code */
	HE_EVENT_RECORD = 10,   /* a0 event, a1 stream */
	HE_MEMCPY_HTOD = 11,    /* a0 dst, a1 bytes, a2 stream */
	HE_MEMCPY_DTOH = 12,    /* a0 dst, a1 bytes, a2 stream */
	HE_MEMCPY_ASYNC = 13,   /* a0 dst, a1 src, a2 bytes, a3 stream */
	HE_FUNC_NAME = 14,      /* a0 function, str name (cuModuleGetFunction) */
	HE_KERNEL_NAME = 15,    /* a0 kernel, str name (cuLibraryGetKernel) */
	HE_KERNEL_FUNC = 16,    /* a0 kernel, a1 function (cuKernelGetFunction) */
	HE_ACCEPT = 17,         /* a0 client handle, a1 server handle, a2 UVStream object (uv_accept) */
	HE_PEER = 18,           /* a0 handle, a1 peer port, a2 address family (uv_tcp_getpeername) */
	HE_SEND = 19,           /* a0 handle or UVStream object, a1 bytes, a2 he_send_fn */
	HE_CLOSE = 20,          /* a0 handle (uv_close) */
	HE_TYPE_MAX,
};

/* Which libuv function produced HE_SEND. */
enum he_send_fn {
	SEND_UV_TRY_WRITE = 0,  /* a0 is the libuv handle */
	SEND_UV_WRITE = 1,      /* a0 is the libuv handle */
	SEND_STREAM_WRITE = 2,  /* a0 is the UVStream object (uvloop transport.write) */
};

/* flags */
#define HE_FLAG_PTSZ 0x1 /* per-thread default stream variant (_ptsz) */

struct he_event {
	__u64 ts;    /* CLOCK_MONOTONIC in ns, same clock as time.monotonic_ns() */
	__u32 pid;
	__u32 tid;
	__u16 type;
	__u16 flags;
	__u32 pad;
	__u64 a0;
	__u64 a1;
	__u64 a2;
	__u64 a3;
	char str[HE_STR_LEN];
};

/* Saved arguments between a uprobe and its uretprobe, keyed by thread. */
struct he_saved {
	__u64 p0;
	__u64 p1;
	__u64 p2;
};

struct he_conn_key {
	__u32 pid;
	__u32 pad;
	__u64 handle;
};

#endif
