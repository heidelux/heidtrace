"""Turn host-events output into per-iteration and per-request tables.

Usage:
    python analysis/timeline.py <run-dir>

<run-dir> is the output directory of scripts/run.sh host-events with
workloads/vllm_session.py, so it holds probe.out and session/marks.json and
session/requests.json.

Writes into <run-dir>/analysis/:
    iterations.csv  one row per engine iteration in the serving window
    requests.csv    one row per client request
    report.md       summary and consistency checks

Only the standard library is used.

How the events are read (vLLM 0.11 V1 engine):
  - The engine process is the one with the most kernel launches. The API
    server process is the one with accepted connections (T1).
  - An iteration ends when the engine returns from cuEventSynchronize or
    cuStreamSynchronize (T4) after copying the sampled token ids to the host.
  - That device-to-host copy holds one int64 per running request, so its size
    divided by 8 gives the batch size seen from the GPU side.
  - Each streamed chunk is one UVStream.write on the client connection (T1).
    The connection is matched to the client request by its peer port.
  - An iteration counts as prefill when a request got its first send right
    after it. This rule works in both eager and CUDA Graph mode.
"""

import bisect
import csv
import json
import os
import statistics
import sys
from collections import Counter

SYNC_EXIT = {"event_sync_exit", "stream_sync_exit"}
SYNC_ENTER = {"event_sync_enter", "stream_sync_enter"}


def load_events(path):
    events = []
    with open(path) as f:
        for row in csv.DictReader(f):
            events.append((
                int(row["ts_ns"]), int(row["pid"]), row["event"],
                int(row["a0"], 16), int(row["a1"], 16), int(row["a2"], 16),
                int(row["a3"], 16), row["str"],
            ))
    events.sort(key=lambda e: e[0])
    return events


def pct(values, p):
    if not values:
        return float("nan")
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main(run):
    events = load_events(os.path.join(run, "probe.out"))
    marks = json.load(open(os.path.join(run, "session", "marks.json")))
    requests = json.load(open(os.path.join(run, "session", "requests.json")))
    out_dir = os.path.join(run, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    launches = Counter(e[1] for e in events if e[2] in ("launch", "launch_ex", "graph_launch"))
    engine = launches.most_common(1)[0][0]
    api_pids = {e[1] for e in events if e[2] == "accept"}
    api = api_pids.pop() if len(api_pids) == 1 else None

    t_ready = marks["t_ready_ns"]
    t_end = marks["t_requests_end_ns"]

    # ---- kernel names: function handle -> name -------------------------
    names = {}
    kernel_names = {}
    for ts, pid, ev, a0, a1, a2, a3, s in events:
        if ev == "func_name":
            names[a0] = s
        elif ev == "kernel_name":
            kernel_names[a0] = s
            names[a0] = s  # CUkernel handles can be passed as CUfunction
    for ts, pid, ev, a0, a1, a2, a3, s in events:
        if ev == "kernel_func" and a0 in kernel_names:
            names[a1] = kernel_names[a0]

    # ---- engine iterations in the serving window ------------------------
    eng = [e for e in events if e[1] == engine and t_ready <= e[0] <= t_end]
    iterations = []
    cur = {"t_start": None, "launch": 0, "launch_ex": 0, "graph_launch": 0,
           "htod_bytes": 0, "htod_calls": 0, "dtoh_bytes": 0, "sync_enter": None,
           "kernels": Counter(), "unnamed": 0}
    for ts, pid, ev, a0, a1, a2, a3, s in eng:
        # A step starts at its first event, so idle time between steps is
        # not counted in its duration.
        if cur["t_start"] is None:
            cur["t_start"] = ts
        if ev in ("launch", "launch_ex"):
            cur[ev] += 1
            if a0 in names:
                cur["kernels"][names[a0]] += 1
            else:
                cur["unnamed"] += 1
        elif ev == "graph_launch":
            cur["graph_launch"] += 1
        elif ev == "memcpy_htod":
            cur["htod_bytes"] += a1
            cur["htod_calls"] += 1
        elif ev == "memcpy_dtoh":
            cur["dtoh_bytes"] = a1  # the last copy before the sync
        elif ev in SYNC_ENTER:
            cur["sync_enter"] = ts
        elif ev in SYNC_EXIT and cur["dtoh_bytes"] and cur["sync_enter"]:
            cur["t_end"] = ts
            iterations.append(cur)
            cur = {"t_start": None, "launch": 0, "launch_ex": 0, "graph_launch": 0,
                   "htod_bytes": 0, "htod_calls": 0, "dtoh_bytes": 0, "sync_enter": None,
                   "kernels": Counter(), "unnamed": 0}
    for i, it in enumerate(iterations):
        it["index"] = i
        it["n_seqs"] = it["dtoh_bytes"] // 8
        it["sync_wait_us"] = (it["t_end"] - it["sync_enter"]) / 1000
        it["duration_us"] = (it["t_end"] - it["t_start"]) / 1000

    # ---- client connections (T1) ----------------------------------------
    # Handle and UVStream pointers are reused after close, so connections are
    # tracked while open and stored by peer port.
    port_conns = {}
    cur_by_obj, cur_by_handle = {}, {}
    for ts, pid, ev, a0, a1, a2, a3, s in events:
        if pid != api:
            continue
        if ev == "accept":
            info = {"t_accept": ts, "port": None, "sends": [], "bytes": []}
            cur_by_obj[a2] = info
            cur_by_handle[a0] = info
        elif ev == "peer" and a0 in cur_by_handle:
            cur_by_handle[a0]["port"] = a1
            port_conns[a1] = cur_by_handle[a0]
        elif ev == "send" and a0 in cur_by_obj:
            cur_by_obj[a0]["sends"].append(ts)
            cur_by_obj[a0]["bytes"].append(a1)
        elif ev == "close" and a0 in cur_by_handle:
            info = cur_by_handle.pop(a0)
            info["t_close"] = ts
            for k in [k for k, v in cur_by_obj.items() if v is info]:
                cur_by_obj.pop(k)

    # ---- match requests to connections and token sends to iterations ----
    ends = [it["t_end"] for it in iterations]
    req_rows = []
    member_count = Counter()  # iteration index -> number of requests that got a token after it
    first_count = Counter()   # iteration index -> number of requests that got their first send after it
    delays = []
    for r in requests:
        c = port_conns.get(r.get("local_port"))
        row = {"id": r["id"], "port": r.get("local_port"), "matched": c is not None,
               "completion_tokens": r.get("completion_tokens"),
               "client_chunks": r.get("content_chunks"),
               "server_sends": len(c["sends"]) if c else 0}
        if c:
            # the first send is the HTTP response head; data sends follow
            sends = c["sends"]
            row["sends_minus_tokens"] = len(sends) - (r.get("completion_tokens") or 0)
            # server send -> client receive delay for every content chunk
            for t_recv in r.get("chunks_ns", []):
                k = bisect.bisect_right(sends, t_recv) - 1
                if k >= 0:
                    delays.append((t_recv - sends[k]) / 1000)
            # The first send is the HTTP response head. The API server writes it
            # when the request arrives, before the engine has run it, so it is
            # left out. Every later send belongs to the latest iteration that
            # ended before it.
            data_sends = sends[1:]
            its = set()
            k = bisect.bisect_right(ends, data_sends[0]) - 1 if data_sends else -1
            if k >= 0:
                first_count[k] += 1
            for t in data_sends:
                k = bisect.bisect_right(ends, t) - 1
                if k >= 0:
                    its.add(k)
            for k in its:
                member_count[k] += 1
            row["iterations_seen"] = len(its)
        req_rows.append(row)

    # kind comes from T1: the iteration after which a request got its first
    # token ran its prefill. batch_changed comes from T5: the engine copies
    # more input buffers to the device than in a plain decode step when a
    # request joins or leaves the batch.
    usual_htod = Counter(it["htod_calls"] for it in iterations).most_common(1)[0][0] if iterations else 0
    for it in iterations:
        it["members_t1"] = member_count.get(it["index"], 0)
        it["new_requests"] = first_count.get(it["index"], 0)
        it["kind"] = "prefill" if it["new_requests"] else "decode"
        it["batch_changed"] = it["htod_calls"] > usual_htod
    for prev, it in zip(iterations, iterations[1:]):
        it["left"] = it["n_seqs"] < prev["n_seqs"]

    # ---- write tables -----------------------------------------------------
    with open(os.path.join(out_dir, "iterations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "kind", "batch_changed", "t_start_ns", "t_end_ns", "duration_us", "sync_wait_us",
                    "launch", "launch_ex", "graph_launch", "htod_calls", "htod_bytes",
                    "dtoh_bytes", "n_seqs_gpu", "members_t1", "new_requests", "unnamed_launches",
                    "top_kernel"])
        for it in iterations:
            top = it["kernels"].most_common(1)[0][0][:60] if it["kernels"] else ""
            w.writerow([it["index"], it["kind"], int(it["batch_changed"]), it["t_start"], it["t_end"],
                        f"{it['duration_us']:.0f}", f"{it['sync_wait_us']:.0f}",
                        it["launch"], it["launch_ex"], it["graph_launch"], it["htod_calls"],
                        it["htod_bytes"], it["dtoh_bytes"], it["n_seqs"], it["members_t1"],
                        it["new_requests"], it["unnamed"], top])
    with open(os.path.join(out_dir, "requests.csv"), "w", newline="") as f:
        keys = ["id", "port", "matched", "completion_tokens", "client_chunks",
                "server_sends", "sends_minus_tokens", "iterations_seen"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in req_rows:
            w.writerow(row)

    # ---- report -------------------------------------------------------------
    decode = [it for it in iterations if it["kind"] == "decode"]
    prefill = [it for it in iterations if it["kind"] == "prefill"]
    total_tokens = sum(r.get("completion_tokens") or 0 for r in requests)
    seq_steps = sum(it["n_seqs"] for it in iterations)
    agree = sum(1 for it in iterations if it["members_t1"] == it["n_seqs"])
    off_by = Counter(it["members_t1"] - it["n_seqs"] for it in iterations)
    all_launch = sum(it["launch"] + it["launch_ex"] for it in iterations)
    unnamed = sum(it["unnamed"] for it in iterations)
    matched = sum(1 for r in req_rows if r["matched"])
    smt = Counter(r.get("sends_minus_tokens") for r in req_rows if r["matched"])
    changed = [it for it in iterations[1:] if it["batch_changed"]]
    changed_new = sum(1 for it in changed if it["kind"] == "prefill")
    changed_left = sum(1 for it in changed if it["kind"] != "prefill" and it.get("left"))
    prefill_unchanged = sum(1 for it in prefill[1:] if not it["batch_changed"])
    iters_vs_tokens = Counter((r.get("iterations_seen") or 0) - (r.get("completion_tokens") or 0)
                              for r in req_rows if r["matched"])
    kernels = Counter()
    for it in decode:
        kernels.update(it["kernels"])

    lines = [
        f"# host-events timeline: {os.path.basename(os.path.normpath(run))}",
        "",
        f"Mode {marks.get('mode')}, engine pid {engine}, API server pid {api}.",
        "Serving window from /health 200 to the end of the last request.",
        "",
        "## Engine iterations (T2 to T5)",
        "",
        f"- iterations: {len(iterations)} ({len(prefill)} that started a request, {len(decode)} decode only)",
        f"- sum of batch sizes from the device-to-host copy: {seq_steps}",
        f"- tokens reported by the clients: {total_tokens}",
        f"- kernel launches in the window: {all_launch}, without a known name: {unnamed}",
        f"- decode iteration duration: median {statistics.median([it['duration_us'] for it in decode]) if decode else float('nan'):.0f} us, "
        f"p99 {pct([it['duration_us'] for it in decode], 99):.0f} us",
        f"- launches per decode iteration: {Counter(it['launch'] + it['launch_ex'] for it in decode).most_common(3)}",
        f"- graph launches per decode iteration: {Counter(it['graph_launch'] for it in decode).most_common(3)}",
        "",
        "Most launched kernels outside CUDA graphs in decode iterations:",
        "",
    ]
    for name, n in kernels.most_common(8):
        lines.append(f"- {n} x `{name[:90]}`")
    lines += [
        "",
        "## Client connections (T1)",
        "",
        f"- requests matched to a server connection by peer port: {matched} of {len(req_rows)}",
        f"- server sends minus completion tokens per request: {dict(sorted(smt.items()))}",
        f"- server send to client receive delay: median {pct(delays, 50):.0f} us, p99 {pct(delays, 99):.0f} us, "
        f"min {min(delays) if delays else float('nan'):.0f} us",
        "",
        "## Batch membership (T1 against the GPU-side batch size)",
        "",
        "Each send after the HTTP response head is assigned to the latest iteration",
        "that ended before it.",
        "",
        f"- iterations where the number of connections that got a token equals the batch size: "
        f"{agree} of {len(iterations)} ({100 * agree / max(1, len(iterations)):.1f}%)",
        f"- difference (connections minus batch size): {dict(sorted(off_by.items()))}",
        f"- iterations seen per request minus its tokens: {dict(sorted(iters_vs_tokens.items()))}",
        "",
        "## Batch changes seen in the input copies (T5 against T1)",
        "",
        f"- iterations with more host-to-device copies than a plain decode step ({usual_htod}): "
        f"{len(changed)} after the first iteration",
        f"- of these, a request got its first token: {changed_new}; a request left the batch: "
        f"{changed_left}; neither: {len(changed) - changed_new - changed_left}",
        f"- prefill iterations from T1 without extra copies: {prefill_unchanged}",
        "",
    ]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
