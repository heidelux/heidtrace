# host-events output format

`probes/host-events/host_events` prints one CSV line per event to standard
output. `scripts/run.sh` saves it as `probe.out`.

```text
ts_ns,pid,tid,event,flags,a0,a1,a2,a3,str
```

- `ts_ns` is `CLOCK_MONOTONIC` in nanoseconds, from `bpf_ktime_get_ns`. It is
  the same clock as Python `time.monotonic_ns()` on the same machine.
- `pid` and `tid` are the process and thread of the caller.
- `flags` is 1 for the `_ptsz` (per-thread default stream) variant of a call.
- `a0` to `a3` are hexadecimal. Their meaning depends on the event.
- `str` holds a kernel name and is empty otherwise.

The ids are defined in `probes/host-events/host_events.h`.

| Event | Point | Arguments |
|---|---|---|
| `launch` | T2 | a0 function, a1 grid x \| y<<32, a2 grid z, a3 block x \| y<<32 |
| `launch_ex` | T2 | a0 function, a1 grid x \| y<<32, a2 grid z \| block x<<32, a3 stream |
| `graph_launch` | T3 | a0 graph exec, a1 stream |
| `stream_sync_enter`, `stream_sync_exit` | T4 | enter: a0 stream; exit: a0 return code |
| `event_sync_enter`, `event_sync_exit` | T4 | enter: a0 event; exit: a0 return code |
| `ctx_sync_enter`, `ctx_sync_exit` | T4 | exit: a0 return code |
| `event_record` | T4 | a0 event, a1 stream |
| `memcpy_htod` | T5 | a0 device pointer, a1 bytes, a2 stream |
| `memcpy_dtoh` | T4 | a0 host pointer, a1 bytes, a2 stream |
| `memcpy_async` | T5 | a0 dst, a1 src, a2 bytes, a3 stream |
| `func_name` | T2 | a0 function, str name (`cuModuleGetFunction`) |
| `kernel_name` | T2 | a0 kernel, str name (`cuLibraryGetKernel`) |
| `kernel_func` | T2 | a0 kernel, a1 function (`cuKernelGetFunction`) |
| `accept` | T1 | a0 client handle, a1 server handle, a2 uvloop stream object |
| `peer` | T1 | a0 client handle, a1 peer port, a2 address family |
| `send` | T1 | a0 handle or stream object, a1 bytes, a2 source (0 `uv_try_write`, 1 `uv_write`, 2 `UVStream.write`) |
| `close` | T1 | a0 client handle |

T1 events are only emitted for connections accepted while the probe runs.

## Reading a vLLM run

`heidtrace timeline` and `heidtrace top` rely on these patterns, seen in vLLM 0.11.0 V1:

- The engine core process makes almost all launches. The API server process is
  the one with `accept` events.
- Each engine step ends with a `memcpy_dtoh` of the sampled token ids
  (8 bytes per running sequence) followed by `event_sync_enter` and
  `event_sync_exit`. The size of that copy gives the batch size.
- The peer port in a `peer` event is the local port of the client socket, so a
  client that records its own port can be matched to its server connection.
- The first `send` on a connection is the HTTP response head. vLLM writes it
  before the engine runs the request. Every later `send` carries data.
