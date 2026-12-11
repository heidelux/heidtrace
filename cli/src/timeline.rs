//! `heidtrace timeline <run-dir>`: per-iteration and per-request tables.
//!
//! `<run-dir>` is the output directory of `scripts/run.sh host-events` around
//! `heidtrace session`, so it holds `probe.out`, `session/marks.json`,
//! and `session/requests.json`. The tables go to `<run-dir>/analysis/`:
//! `iterations.csv`, `requests.csv`, and `report.md`.
//!
//! How the events are read (vLLM 0.11 V1 engine):
//! - The engine process is the one with the most kernel launches. The API
//!   server process is the one with accepted connections (T1).
//! - An iteration ends when the engine returns from cuEventSynchronize or
//!   cuStreamSynchronize (T4) after copying the sampled token ids to the host.
//!   It starts at its first event, so idle time between iterations is not
//!   counted.
//! - That device-to-host copy holds one int64 per running request, so its size
//!   divided by 8 gives the batch size seen from the GPU side.
//! - Each streamed chunk is one UVStream.write on the client connection (T1).
//!   The connection is matched to the client request by its peer port. The
//!   first send is the HTTP response head, written before the engine runs the
//!   request, so it is left out.
//! - An iteration counts as prefill when a request got its first data send
//!   right after it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::event::{parse_line, Event, Kind, Names};
use crate::json::{self, Value};

#[derive(Default)]
struct Iteration {
    t_start: u64,
    t_end: u64,
    sync_enter: u64,
    launch: u64,
    launch_ex: u64,
    graph: u64,
    htod_calls: u64,
    htod_bytes: u64,
    dtoh_bytes: u64,
    kernels: HashMap<u64, u64>,
    unnamed: u64,
    // filled in later
    n_seqs: u64,
    members: u64,
    new_requests: u64,
    batch_changed: bool,
    left: bool,
}

impl Iteration {
    fn duration_us(&self) -> f64 {
        (self.t_end - self.t_start) as f64 / 1000.0
    }
    fn prefill(&self) -> bool {
        self.new_requests > 0
    }
}

struct Conn {
    obj: u64,
    sends: Vec<u64>,
}

struct RequestRow {
    id: String,
    port: Option<u64>,
    completion_tokens: Option<i64>,
    client_chunks: Option<i64>,
    conn: Option<usize>,
    server_sends: usize,
    sends_minus_tokens: Option<i64>,
    iterations_seen: Option<usize>,
}

fn pct(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let k = (v.len() - 1) as f64 * p / 100.0;
    let lo = k as usize;
    let hi = (lo + 1).min(v.len() - 1);
    Some(v[lo] + (v[hi] - v[lo]) * (k - lo as f64))
}

fn f0(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.0}")).unwrap_or_else(|| "nan".into())
}

/// Python-like `{k: v, ...}` for a small histogram.
fn hist<K: Ord + std::fmt::Display>(h: &BTreeMap<K, u64>) -> String {
    let items: Vec<String> = h.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    format!("{{{}}}", items.join(", "))
}

/// The three most common values with their counts.
fn most_common(values: impl Iterator<Item = u64>) -> String {
    let mut counts: HashMap<u64, u64> = HashMap::new();
    for v in values {
        *counts.entry(v).or_default() += 1;
    }
    let mut items: Vec<(u64, u64)> = counts.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let parts: Vec<String> = items
        .iter()
        .take(3)
        .map(|(v, n)| format!("({v}, {n})"))
        .collect();
    format!("[{}]", parts.join(", "))
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn opt<T: ToString>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn run(run: &Path) -> Result<(), String> {
    let probe = run.join("probe.out");
    let text = fs::read_to_string(&probe).map_err(|e| format!("{}: {e}", probe.display()))?;
    let marks = read_json(&run.join("session").join("marks.json"))?;
    let requests = read_json(&run.join("session").join("requests.json"))?;
    let requests = requests.as_array().ok_or("requests.json is not a list")?;
    let out_dir = run.join("analysis");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    // ---- events and kernel names --------------------------------------------
    let mut events: Vec<Event> = Vec::new();
    let mut name_events: Vec<Event> = Vec::new();
    for line in text.lines() {
        if let Some(e) = parse_line(line) {
            if e.kind.is_name() {
                name_events.push(e);
            } else {
                events.push(e);
            }
        }
    }
    events.sort_by_key(|e| e.ts);
    let mut names = Names::new();
    // Names first, then the kernel to function mappings that refer to them.
    for e in name_events.iter().filter(|e| e.kind != Kind::KernelFunc) {
        names.observe(e);
    }
    for e in name_events.iter().filter(|e| e.kind == Kind::KernelFunc) {
        names.observe(e);
    }

    let mut launches: HashMap<u32, u64> = HashMap::new();
    let mut api_pids: HashSet<u32> = HashSet::new();
    for e in &events {
        if e.kind.is_launch() || e.kind == Kind::GraphLaunch {
            *launches.entry(e.pid).or_default() += 1;
        }
        if e.kind == Kind::Accept {
            api_pids.insert(e.pid);
        }
    }
    let engine = launches
        .iter()
        .max_by_key(|(_, n)| **n)
        .map(|(p, _)| *p)
        .ok_or("no kernel launches in probe.out")?;
    let api = if api_pids.len() == 1 {
        api_pids.iter().next().copied()
    } else {
        None
    };

    let mark = |key: &str| {
        marks
            .get(key)
            .and_then(Value::as_i64)
            .ok_or(format!("marks.json has no {key}"))
    };
    let t_ready = mark("t_ready_ns")? as u64;
    let t_end = mark("t_requests_end_ns")? as u64;
    let mode = marks.get("mode").map(Value::to_text).unwrap_or_default();

    // ---- engine iterations in the serving window -------------------------------
    let mut iterations: Vec<Iteration> = Vec::new();
    let mut cur: Option<Iteration> = None;
    let mut sync_enter: Option<u64> = None;
    for e in events
        .iter()
        .filter(|e| e.pid == engine && t_ready <= e.ts && e.ts <= t_end)
    {
        let it = cur.get_or_insert_with(|| Iteration {
            t_start: e.ts,
            ..Default::default()
        });
        match e.kind {
            Kind::Launch | Kind::LaunchEx => {
                if e.kind == Kind::Launch {
                    it.launch += 1;
                } else {
                    it.launch_ex += 1;
                }
                if names.known(e.a[0]) {
                    *it.kernels.entry(e.a[0]).or_default() += 1;
                } else {
                    it.unnamed += 1;
                }
            }
            Kind::GraphLaunch => it.graph += 1,
            Kind::MemcpyHtod => {
                it.htod_bytes += e.a[1];
                it.htod_calls += 1;
            }
            Kind::MemcpyDtoh => it.dtoh_bytes = e.a[1], // the last copy before the sync
            k if k.is_sync_enter() => sync_enter = Some(e.ts),
            k if k.is_sync_exit() && it.dtoh_bytes > 0 && sync_enter.is_some() => {
                let mut done = cur.take().unwrap();
                done.t_end = e.ts;
                done.sync_enter = sync_enter.take().unwrap();
                done.n_seqs = done.dtoh_bytes / 8;
                iterations.push(done);
            }
            _ => {}
        }
    }

    // ---- client connections (T1) ------------------------------------------------
    // Handle and UVStream pointers are reused after close, so connections are
    // tracked while open and stored by peer port.
    let mut conns: Vec<Conn> = Vec::new();
    let mut by_handle: HashMap<u64, usize> = HashMap::new();
    let mut by_obj: HashMap<u64, usize> = HashMap::new();
    let mut by_port: HashMap<u64, usize> = HashMap::new();
    for e in events
        .iter()
        .filter(|e| Some(e.pid) == api && e.kind.is_conn())
    {
        match e.kind {
            Kind::Accept => {
                conns.push(Conn {
                    obj: e.a[2],
                    sends: Vec::new(),
                });
                by_handle.insert(e.a[0], conns.len() - 1);
                by_obj.insert(e.a[2], conns.len() - 1);
            }
            Kind::Peer => {
                if let Some(&i) = by_handle.get(&e.a[0]) {
                    by_port.insert(e.a[1], i);
                }
            }
            Kind::Send => {
                if let Some(&i) = by_obj.get(&e.a[0]) {
                    conns[i].sends.push(e.ts);
                }
            }
            Kind::Close => {
                if let Some(i) = by_handle.remove(&e.a[0]) {
                    if by_obj.get(&conns[i].obj) == Some(&i) {
                        by_obj.remove(&conns[i].obj);
                    }
                }
            }
            _ => {}
        }
    }

    // ---- match requests to connections and token sends to iterations ----------
    let ends: Vec<u64> = iterations.iter().map(|it| it.t_end).collect();
    let latest_before =
        |t: u64| -> Option<usize> { ends.partition_point(|&x| x <= t).checked_sub(1) };
    let mut rows: Vec<RequestRow> = Vec::new();
    let mut delays: Vec<f64> = Vec::new();
    for r in requests {
        let port = r
            .get("local_port")
            .and_then(Value::as_i64)
            .map(|p| p as u64);
        let tokens = r.get("completion_tokens").and_then(Value::as_i64);
        let conn = port.and_then(|p| by_port.get(&p).copied());
        let mut row = RequestRow {
            id: r.get("id").map(Value::to_text).unwrap_or_default(),
            port,
            completion_tokens: tokens,
            client_chunks: r.get("content_chunks").and_then(Value::as_i64),
            conn,
            server_sends: conn.map(|i| conns[i].sends.len()).unwrap_or(0),
            sends_minus_tokens: None,
            iterations_seen: None,
        };
        if let Some(i) = conn {
            let sends = &conns[i].sends;
            row.sends_minus_tokens = Some(sends.len() as i64 - tokens.unwrap_or(0));
            // server send -> client receive delay for every content chunk
            for t in r.get("chunks_ns").and_then(Value::as_array).unwrap_or(&[]) {
                if let Some(t_recv) = t.as_i64() {
                    let t_recv = t_recv as u64;
                    if let Some(k) = sends.partition_point(|&x| x <= t_recv).checked_sub(1) {
                        delays.push((t_recv as f64 - sends[k] as f64) / 1000.0);
                    }
                }
            }
            let data_sends = sends.get(1..).unwrap_or(&[]);
            if let Some(k) = data_sends.first().and_then(|&t| latest_before(t)) {
                iterations[k].new_requests += 1;
            }
            let seen: HashSet<usize> = data_sends
                .iter()
                .filter_map(|&t| latest_before(t))
                .collect();
            for &k in &seen {
                iterations[k].members += 1;
            }
            row.iterations_seen = Some(seen.len());
        }
        rows.push(row);
    }

    // batch_changed comes from T5: the engine copies more input buffers to the
    // device than in a plain decode step when a request joins or leaves.
    let mut htod_counts: HashMap<u64, u64> = HashMap::new();
    for it in &iterations {
        *htod_counts.entry(it.htod_calls).or_default() += 1;
    }
    let usual_htod = htod_counts
        .iter()
        .max_by_key(|(v, n)| (**n, std::cmp::Reverse(**v)))
        .map(|(v, _)| *v)
        .unwrap_or(0);
    for i in 0..iterations.len() {
        iterations[i].batch_changed = iterations[i].htod_calls > usual_htod;
        if i > 0 {
            iterations[i].left = iterations[i].n_seqs < iterations[i - 1].n_seqs;
        }
    }

    // ---- tables -----------------------------------------------------------------
    let mut kernel_handles: Vec<u64> = iterations
        .iter()
        .flat_map(|it| it.kernels.keys().copied())
        .collect();
    kernel_handles.sort_unstable();
    kernel_handles.dedup();
    let short: HashMap<u64, String> = kernel_handles
        .iter()
        .copied()
        .zip(names.resolve(&kernel_handles))
        .collect();
    let by_name = |kernels: &HashMap<u64, u64>| -> Vec<(String, u64)> {
        let mut m: HashMap<&str, u64> = HashMap::new();
        for (h, n) in kernels {
            *m.entry(short[h].as_str()).or_default() += n;
        }
        let mut v: Vec<(String, u64)> = m.into_iter().map(|(k, n)| (k.to_string(), n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    };

    let mut csv = String::from(
        "index,kind,batch_changed,t_start_ns,t_end_ns,duration_us,sync_wait_us,launch,launch_ex,graph_launch,\
         htod_calls,htod_bytes,dtoh_bytes,n_seqs_gpu,members_t1,new_requests,unnamed_launches,top_kernel\n",
    );
    for (i, it) in iterations.iter().enumerate() {
        let top = by_name(&it.kernels)
            .first()
            .map(|(n, _)| n.clone())
            .unwrap_or_default();
        let _ = writeln!(
            csv,
            "{i},{},{},{},{},{:.0},{:.0},{},{},{},{},{},{},{},{},{},{},{}",
            if it.prefill() { "prefill" } else { "decode" },
            it.batch_changed as u8,
            it.t_start,
            it.t_end,
            it.duration_us(),
            (it.t_end - it.sync_enter) as f64 / 1000.0,
            it.launch,
            it.launch_ex,
            it.graph,
            it.htod_calls,
            it.htod_bytes,
            it.dtoh_bytes,
            it.n_seqs,
            it.members,
            it.new_requests,
            it.unnamed,
            csv_field(&top)
        );
    }
    write(&out_dir.join("iterations.csv"), &csv)?;

    let mut csv = String::from(
        "id,port,matched,completion_tokens,client_chunks,server_sends,sends_minus_tokens,iterations_seen\n",
    );
    for r in &rows {
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{}",
            csv_field(&r.id),
            opt(r.port),
            if r.conn.is_some() { "True" } else { "False" },
            opt(r.completion_tokens),
            opt(r.client_chunks),
            r.server_sends,
            opt(r.sends_minus_tokens),
            opt(r.iterations_seen)
        );
    }
    write(&out_dir.join("requests.csv"), &csv)?;

    // ---- report -----------------------------------------------------------------
    let decode: Vec<&Iteration> = iterations.iter().filter(|it| !it.prefill()).collect();
    let prefill: Vec<&Iteration> = iterations.iter().filter(|it| it.prefill()).collect();
    let total_tokens: i64 = rows.iter().map(|r| r.completion_tokens.unwrap_or(0)).sum();
    let seq_steps: u64 = iterations.iter().map(|it| it.n_seqs).sum();
    let agree = iterations
        .iter()
        .filter(|it| it.members == it.n_seqs)
        .count();
    let mut off_by: BTreeMap<i64, u64> = BTreeMap::new();
    for it in &iterations {
        *off_by
            .entry(it.members as i64 - it.n_seqs as i64)
            .or_default() += 1;
    }
    let all_launch: u64 = iterations.iter().map(|it| it.launch + it.launch_ex).sum();
    let unnamed: u64 = iterations.iter().map(|it| it.unnamed).sum();
    let matched: Vec<&RequestRow> = rows.iter().filter(|r| r.conn.is_some()).collect();
    let mut smt: BTreeMap<i64, u64> = BTreeMap::new();
    let mut seen_vs_tokens: BTreeMap<i64, u64> = BTreeMap::new();
    for r in &matched {
        *smt.entry(r.sends_minus_tokens.unwrap_or(0)).or_default() += 1;
        *seen_vs_tokens
            .entry(r.iterations_seen.unwrap_or(0) as i64 - r.completion_tokens.unwrap_or(0))
            .or_default() += 1;
    }
    let changed: Vec<&Iteration> = iterations
        .iter()
        .skip(1)
        .filter(|it| it.batch_changed)
        .collect();
    let changed_new = changed.iter().filter(|it| it.prefill()).count();
    let changed_left = changed.iter().filter(|it| !it.prefill() && it.left).count();
    let prefill_unchanged = prefill
        .iter()
        .skip(1)
        .filter(|it| !it.batch_changed)
        .count();
    let decode_us: Vec<f64> = decode.iter().map(|it| it.duration_us()).collect();
    let mut decode_kernels: HashMap<u64, u64> = HashMap::new();
    for it in &decode {
        for (h, n) in &it.kernels {
            *decode_kernels.entry(*h).or_default() += n;
        }
    }
    let run_name = run
        .canonicalize()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));

    let mut r = String::new();
    let _ = writeln!(
        r,
        "# host-events timeline: {}",
        run_name.unwrap_or_else(|| run.display().to_string())
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "Mode {mode}, engine pid {engine}, API server pid {}.",
        opt(api)
    );
    let _ = writeln!(
        r,
        "Serving window from /health 200 to the end of the last request."
    );
    let _ = writeln!(r);
    let _ = writeln!(r, "## Engine iterations (T2 to T5)");
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "- iterations: {} ({} that started a request, {} decode only)",
        iterations.len(),
        prefill.len(),
        decode.len()
    );
    let _ = writeln!(
        r,
        "- sum of batch sizes from the device-to-host copy: {seq_steps}"
    );
    let _ = writeln!(r, "- tokens reported by the clients: {total_tokens}");
    let _ = writeln!(
        r,
        "- kernel launches in the window: {all_launch}, without a known name: {unnamed}"
    );
    let _ = writeln!(
        r,
        "- decode iteration duration: median {} us, p99 {} us",
        f0(pct(&decode_us, 50.0)),
        f0(pct(&decode_us, 99.0))
    );
    let _ = writeln!(
        r,
        "- launches per decode iteration: {}",
        most_common(decode.iter().map(|it| it.launch + it.launch_ex))
    );
    let _ = writeln!(
        r,
        "- graph launches per decode iteration: {}",
        most_common(decode.iter().map(|it| it.graph))
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "Most launched kernels outside CUDA graphs in decode iterations:"
    );
    let _ = writeln!(r);
    for (name, n) in by_name(&decode_kernels).iter().take(8) {
        let _ = writeln!(r, "- {n} x `{}`", name.chars().take(90).collect::<String>());
    }
    let _ = writeln!(r);
    let _ = writeln!(r, "## Client connections (T1)");
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "- requests matched to a server connection by peer port: {} of {}",
        matched.len(),
        rows.len()
    );
    let _ = writeln!(
        r,
        "- server sends minus completion tokens per request: {}",
        hist(&smt)
    );
    let _ = writeln!(
        r,
        "- server send to client receive delay: median {} us, p99 {} us, min {} us",
        f0(pct(&delays, 50.0)),
        f0(pct(&delays, 99.0)),
        f0(delays.iter().copied().reduce(f64::min))
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "## Batch membership (T1 against the GPU-side batch size)"
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "Each send after the HTTP response head is assigned to the latest iteration"
    );
    let _ = writeln!(r, "that ended before it.");
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "- iterations where the number of connections that got a token equals the batch size: {agree} of {} ({:.1}%)",
        iterations.len(),
        100.0 * agree as f64 / iterations.len().max(1) as f64
    );
    let _ = writeln!(
        r,
        "- difference (connections minus batch size): {}",
        hist(&off_by)
    );
    let _ = writeln!(
        r,
        "- iterations seen per request minus its tokens: {}",
        hist(&seen_vs_tokens)
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "## Batch changes seen in the input copies (T5 against T1)"
    );
    let _ = writeln!(r);
    let _ = writeln!(
        r,
        "- iterations with more host-to-device copies than a plain decode step ({usual_htod}): {} after the first iteration",
        changed.len()
    );
    let _ = writeln!(
        r,
        "- of these, a request got its first token: {changed_new}; a request left the batch: {changed_left}; neither: {}",
        changed.len() - changed_new - changed_left
    );
    let _ = writeln!(
        r,
        "- prefill iterations from T1 without extra copies: {prefill_unchanged}"
    );

    write(&out_dir.join("report.md"), &r)?;
    print!("{r}");
    Ok(())
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}
