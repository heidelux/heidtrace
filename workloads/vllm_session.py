"""Start a vLLM server, send a known set of streaming requests, and stop it.

The script records the client side of every request so that host-side
events can be checked against it:

  - one TCP connection per request, with its local port (the server sees it
    as the peer port in the HE_PEER event);
  - the CLOCK_MONOTONIC time of every streamed chunk (time.monotonic_ns(),
    the same clock as the probe timestamps).

Request phases:
  sequential  N requests one after another (batch of one)
  burst       M requests at the same time (one large batch)
  staggered   K requests that start every --stagger-ms with different
              output lengths, so the batch changes while they run

Without a probe:
    python workloads/vllm_session.py --out out/session --mode graph

Under a probe (the bpftime agent goes into vLLM only):
    TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/run -- \\
        python workloads/vllm_session.py --out out/run/session --mode graph

Output in --out: vllm.log, requests.json, marks.json.
"""

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time


def now():
    return time.monotonic_ns()


def wait_ready(port, proc, timeout_s, log_path):
    start = time.time()
    while time.time() - start < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            ok = conn.getresponse().status == 200
            conn.close()
            if ok:
                return True
        except OSError:
            pass
        time.sleep(2)
    return False


def run_request(port, model, req_id, prompt, max_tokens, results):
    rec = {"id": req_id, "max_tokens": max_tokens, "chunks_ns": []}
    rec["t_start_ns"] = now()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        conn.connect()
        rec["local_port"] = conn.sock.getsockname()[1]
        rec["t_connected_ns"] = now()
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        rec["t_sent_ns"] = now()
        resp = conn.getresponse()
        rec["http_status"] = resp.status
        content_chunks = 0
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            t = now()
            data = line[5:].strip()
            if data == b"[DONE]":
                rec["t_done_ns"] = t
                break
            msg = json.loads(data)
            rec.setdefault("server_id", msg.get("id"))
            if msg.get("usage"):
                rec["completion_tokens"] = msg["usage"].get("completion_tokens")
                rec["prompt_tokens"] = msg["usage"].get("prompt_tokens")
            choices = msg.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                rec["chunks_ns"].append(t)
                content_chunks += 1
        rec["content_chunks"] = content_chunks
        conn.close()
        rec["t_closed_ns"] = now()
    except Exception as exc:  # keep going, the error is part of the record
        rec["error"] = repr(exc)
    results.append(rec)


def run_phase(port, model, specs, stagger_ms, results):
    threads = []
    for i, (req_id, prompt, max_tokens) in enumerate(specs):
        if stagger_ms and i:
            time.sleep(stagger_ms / 1000)
        t = threading.Thread(target=run_request,
                             args=(port, model, req_id, prompt, max_tokens, results))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["graph", "eager"], default="graph")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--port", type=int, default=18010)
    ap.add_argument("--sequential", type=int, default=4)
    ap.add_argument("--burst", type=int, default=8)
    ap.add_argument("--staggered", type=int, default=8)
    ap.add_argument("--stagger-ms", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--start-timeout", type=int, default=900)
    ap.add_argument("--vllm-arg", action="append", default=[],
                    help="extra argument for vllm serve, can be repeated")
    args = ap.parse_args()

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu or "," in gpu:
        sys.exit("STOP: set CUDA_VISIBLE_DEVICES to exactly one GPU")
    allowed = os.environ.get("HEIDTRACE_ALLOWED_GPUS", "").split()
    if allowed and gpu not in allowed:
        sys.exit(f"STOP: GPU {gpu} is not in HEIDTRACE_ALLOWED_GPUS")

    os.makedirs(args.out, exist_ok=True)
    marks = {"mode": args.mode, "model": args.model}

    cmd = ["vllm", "serve", args.model, "--dtype", "half", "--max-model-len", "2048",
           "--gpu-memory-utilization", "0.80", "--port", str(args.port)]
    if args.mode == "eager":
        cmd.append("--enforce-eager")
    cmd += args.vllm_arg
    env = dict(os.environ)
    env.setdefault("VLLM_NO_USAGE_STATS", "1")
    preload = os.environ.get("BPFTIME_PRELOAD", "")
    if preload:
        env["LD_PRELOAD"] = preload  # only vLLM gets the bpftime agent

    log = open(os.path.join(args.out, "vllm.log"), "w")
    marks["t_launch_ns"] = now()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    marks["vllm_pid"] = proc.pid
    results = []
    try:
        if not wait_ready(args.port, proc, args.start_timeout, log.name):
            print("vLLM did not become ready")
            return 1
        marks["t_ready_ns"] = now()
        print(f"vLLM ready after {(marks['t_ready_ns'] - marks['t_launch_ns']) / 1e9:.0f} s")

        def prompt(i):
            return f"Count from 1 to 50. Request {i}."

        marks["t_sequential_ns"] = now()
        for i in range(args.sequential):
            run_phase(args.port, args.model, [(f"s{i}", prompt(f"s{i}"), args.max_tokens)], 0, results)
        marks["t_burst_ns"] = now()
        run_phase(args.port, args.model,
                  [(f"b{i}", prompt(f"b{i}"), args.max_tokens) for i in range(args.burst)], 0, results)
        marks["t_staggered_ns"] = now()
        run_phase(args.port, args.model,
                  [(f"g{i}", prompt(f"g{i}"), args.max_tokens + 8 * i) for i in range(args.staggered)],
                  args.stagger_ms, results)
        marks["t_requests_end_ns"] = now()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        marks["t_stopped_ns"] = now()
        log.close()
        with open(os.path.join(args.out, "requests.json"), "w") as f:
            json.dump(sorted(results, key=lambda r: r["t_start_ns"]), f, indent=1)
        with open(os.path.join(args.out, "marks.json"), "w") as f:
            json.dump(marks, f, indent=1)

    ok = sum(1 for r in results if r.get("http_status") == 200 and "error" not in r)
    print(f"requests ok: {ok} of {len(results)}")
    for r in results:
        print(f"  {r['id']:>4} port {r.get('local_port')} status {r.get('http_status')} "
              f"chunks {r.get('content_chunks')} tokens {r.get('completion_tokens')}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
