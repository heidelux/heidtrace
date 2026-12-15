//! `heidtrace session`: start vLLM, send a known set of streaming requests,
//! and stop it.
//!
//! The client side of every request is recorded so that host-side events can
//! be checked against it:
//! - one TCP connection per request, with its local port (the server sees it
//!   as the peer port in the `peer` event);
//! - the CLOCK_MONOTONIC time of every streamed chunk, the same clock as the
//!   probe timestamps.
//!
//! Request phases:
//! - sequential: N requests one after another (batch of one);
//! - burst: M requests at the same time (one large batch);
//! - staggered: K requests that start every `--stagger-ms` with different
//!   output lengths, so the batch changes while they run.
//!
//! Output in `--out`: `vllm.log`, `requests.json`, `marks.json`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::json::{self, quote, Value};

pub struct Options {
    pub out: PathBuf,
    pub mode: String,
    pub model: String,
    pub port: u16,
    pub sequential: usize,
    pub burst: usize,
    pub staggered: usize,
    pub stagger_ms: u64,
    pub max_tokens: u32,
    pub start_timeout: u64,
    pub vllm_args: Vec<String>,
    pub server: Server,
    /// The GPU profile the settings came from, recorded in marks.json.
    pub profile: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            out: PathBuf::new(),
            mode: "graph".into(),
            model: "Qwen/Qwen2.5-1.5B-Instruct".into(),
            port: 18010,
            sequential: 4,
            burst: 8,
            staggered: 8,
            stagger_ms: 150,
            max_tokens: 32,
            start_timeout: 900,
            vllm_args: Vec::new(),
            server: Server::default(),
            profile: None,
        }
    }
}

/// vLLM engine settings that a GPU profile may change. The defaults are the
/// baseline on the Tesla T4.
#[derive(Clone, Debug)]
pub struct Server {
    pub dtype: String,
    pub max_model_len: u32,
    pub gpu_memory_utilization: f64,
    /// Exported as VLLM_ATTENTION_BACKEND when set.
    pub attention_backend: Option<String>,
}

impl Default for Server {
    fn default() -> Self {
        Server {
            dtype: "half".into(),
            max_model_len: 2048,
            gpu_memory_utilization: 0.80,
            attention_backend: None,
        }
    }
}

// ---------------------------------------------------------------- system --

/// The few libc calls the session needs, without extra crates.
pub mod sys {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }

    extern "C" {
        fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn signal(sig: i32, handler: usize) -> usize;
    }

    const CLOCK_MONOTONIC: i32 = 1;
    pub const SIGINT: i32 = 2;
    pub const SIGKILL: i32 = 9;

    pub static STOP: AtomicBool = AtomicBool::new(false);

    /// CLOCK_MONOTONIC in nanoseconds, the clock of bpf_ktime_get_ns.
    pub fn monotonic_ns() -> u64 {
        let mut ts = Timespec { sec: 0, nsec: 0 };
        unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
        ts.sec as u64 * 1_000_000_000 + ts.nsec as u64
    }

    /// Send a signal to a whole process group.
    pub fn kill_group(pgid: u32, sig: i32) {
        unsafe { kill(-(pgid as i32), sig) };
    }

    extern "C" fn on_signal(_: i32) {
        STOP.store(true, Ordering::SeqCst);
    }

    /// Turn SIGHUP, SIGINT, and SIGTERM into a flag, so vLLM is always stopped
    /// before the session exits.
    pub fn catch_signals() {
        for sig in [1, 2, 15] {
            unsafe { signal(sig, on_signal as extern "C" fn(i32) as usize) };
        }
    }

    pub fn stopped() -> bool {
        STOP.load(Ordering::SeqCst)
    }
}

pub fn now() -> u64 {
    sys::monotonic_ns()
}

/// Sleep, but give up early when a stop signal arrives.
fn sleep_or_stop(d: Duration) -> Result<(), String> {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if sys::stopped() {
            return Err("interrupted".into());
        }
        std::thread::sleep(Duration::from_millis(20).min(end - Instant::now()));
    }
    Ok(())
}

// ------------------------------------------------------------------ HTTP --

#[derive(Default)]
pub struct Record {
    pub id: String,
    pub max_tokens: u32,
    pub chunks_ns: Vec<u64>,
    pub t_start_ns: u64,
    pub local_port: Option<u16>,
    t_connected_ns: Option<u64>,
    t_sent_ns: Option<u64>,
    pub http_status: Option<u32>,
    server_id: Option<String>,
    pub completion_tokens: Option<i64>,
    prompt_tokens: Option<i64>,
    t_done_ns: Option<u64>,
    content_chunks: Option<u32>,
    t_closed_ns: Option<u64>,
    pub error: Option<String>,
}

impl Record {
    pub fn new(id: String, max_tokens: u32) -> Self {
        Record {
            id,
            max_tokens,
            t_start_ns: now(),
            ..Default::default()
        }
    }

    fn ok(&self) -> bool {
        self.http_status == Some(200) && self.error.is_none()
    }

    fn to_json(&self) -> String {
        let mut f: Vec<String> = vec![
            format!("\"id\": {}", quote(&self.id)),
            format!("\"max_tokens\": {}", self.max_tokens),
            format!("\"t_start_ns\": {}", self.t_start_ns),
        ];
        let mut num = |k: &str, v: Option<String>| {
            if let Some(v) = v {
                f.push(format!("\"{k}\": {v}"));
            }
        };
        num("local_port", self.local_port.map(|v| v.to_string()));
        num("t_connected_ns", self.t_connected_ns.map(|v| v.to_string()));
        num("t_sent_ns", self.t_sent_ns.map(|v| v.to_string()));
        num("http_status", self.http_status.map(|v| v.to_string()));
        num("server_id", self.server_id.as_deref().map(quote));
        num(
            "completion_tokens",
            self.completion_tokens.map(|v| v.to_string()),
        );
        num("prompt_tokens", self.prompt_tokens.map(|v| v.to_string()));
        num("t_done_ns", self.t_done_ns.map(|v| v.to_string()));
        num("content_chunks", self.content_chunks.map(|v| v.to_string()));
        num("t_closed_ns", self.t_closed_ns.map(|v| v.to_string()));
        num("error", self.error.as_deref().map(quote));
        let chunks: Vec<String> = self.chunks_ns.iter().map(u64::to_string).collect();
        f.push(format!("\"chunks_ns\": [{}]", chunks.join(", ")));
        format!("{{{}}}", f.join(", "))
    }
}

fn io<T>(r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| e.to_string())
}

/// Read the status line and headers. Returns the status and whether the body
/// uses chunked transfer encoding.
fn read_head(r: &mut impl BufRead) -> Result<(u32, bool), String> {
    let mut line = String::new();
    io(r.read_line(&mut line))?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or(format!("bad status line {line:?}"))?;
    let mut chunked = false;
    loop {
        line.clear();
        if io(r.read_line(&mut line))? == 0 || line.trim().is_empty() {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        }
    }
    Ok((status, chunked))
}

fn health(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_secs(5)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    matches!(read_head(&mut BufReader::new(s)), Ok((200, _)))
}

/// Server-sent events: collects lines and handles every complete `data:` line.
pub struct Sse {
    buf: Vec<u8>,
    content: u32,
    /// Text of content chunks that arrived since the caller last took them.
    pub pieces: Vec<String>,
}

impl Sse {
    /// Feed bytes received at time `t`. Returns true after `data: [DONE]`.
    fn feed(&mut self, data: &[u8], t: u64, rec: &mut Record) -> bool {
        self.buf.extend_from_slice(data);
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(payload) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload == "[DONE]" {
                rec.t_done_ns = Some(t);
                return true;
            }
            let Ok(msg) = json::parse(payload) else {
                continue;
            };
            if rec.server_id.is_none() {
                rec.server_id = msg.get("id").and_then(Value::as_str).map(String::from);
            }
            if let Some(usage) = msg.get("usage").filter(|u| !matches!(u, Value::Null)) {
                rec.completion_tokens = usage.get("completion_tokens").and_then(Value::as_i64);
                rec.prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_i64);
            }
            let text = msg
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
                .and_then(|c| c.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            if let Some(text) = text {
                rec.chunks_ns.push(t);
                self.content += 1;
                self.pieces.push(text.to_string());
            }
        }
        false
    }
}

/// Send one streaming chat request. `on_text` gets the receive time and the
/// text of every content chunk as it arrives.
pub fn stream_request(
    rec: &mut Record,
    port: u16,
    model: &str,
    prompt: &str,
    on_text: &mut dyn FnMut(u64, &str),
) -> Result<(), String> {
    let mut s = io(TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))))?;
    io(s.set_read_timeout(Some(Duration::from_secs(300))))?;
    rec.local_port = Some(io(s.local_addr())?.port());
    rec.t_connected_ns = Some(now());
    let body = format!(
        "{{\"model\": {}, \"messages\": [{{\"role\": \"user\", \"content\": {}}}], \"temperature\": 0, \
         \"max_tokens\": {}, \"stream\": true, \"stream_options\": {{\"include_usage\": true}}}}",
        quote(model),
        quote(prompt),
        rec.max_tokens
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    io(s.write_all(req.as_bytes()))?;
    rec.t_sent_ns = Some(now());

    let mut r = BufReader::new(s);
    let (status, chunked) = read_head(&mut r)?;
    rec.http_status = Some(status);
    let mut sse = Sse {
        buf: Vec::new(),
        content: 0,
        pieces: Vec::new(),
    };
    let mut feed = |sse: &mut Sse, data: &[u8], rec: &mut Record| {
        let t = now();
        let done = sse.feed(data, t, rec);
        for p in sse.pieces.drain(..) {
            on_text(t, &p);
        }
        done
    };
    if chunked {
        loop {
            let mut size = String::new();
            if io(r.read_line(&mut size))? == 0 {
                break;
            }
            let size = size.trim().split(';').next().unwrap_or("");
            let size =
                usize::from_str_radix(size, 16).map_err(|_| format!("bad chunk size {size:?}"))?;
            if size == 0 {
                break;
            }
            let mut data = vec![0u8; size + 2]; // the chunk and its CRLF
            io(r.read_exact(&mut data))?;
            if feed(&mut sse, &data[..size], rec) {
                break;
            }
        }
    } else {
        let mut data = [0u8; 8192];
        loop {
            let n = io(r.read(&mut data))?;
            if n == 0 || feed(&mut sse, &data[..n], rec) {
                break;
            }
        }
    }
    rec.content_chunks = Some(sse.content);
    drop(r);
    rec.t_closed_ns = Some(now());
    Ok(())
}

fn run_request(port: u16, model: &str, id: String, prompt: &str, max_tokens: u32) -> Record {
    let mut rec = Record::new(id, max_tokens);
    if let Err(e) = stream_request(&mut rec, port, model, prompt, &mut |_, _| {}) {
        rec.error = Some(e); // keep going, the error is part of the record
    }
    rec
}

fn run_phase(
    port: u16,
    model: &Arc<String>,
    specs: Vec<(String, u32)>,
    stagger: Duration,
    results: &Arc<Mutex<Vec<Record>>>,
) -> Result<(), String> {
    let done = Arc::new(AtomicUsize::new(0));
    let n = specs.len();
    for (i, (id, max_tokens)) in specs.into_iter().enumerate() {
        if i > 0 && !stagger.is_zero() {
            sleep_or_stop(stagger)?;
        }
        let (model, results, done) = (model.clone(), results.clone(), done.clone());
        std::thread::spawn(move || {
            let prompt = format!("Count from 1 to 50. Request {id}.");
            let rec = run_request(port, &model, id, &prompt, max_tokens);
            results.lock().unwrap_or_else(|e| e.into_inner()).push(rec);
            done.fetch_add(1, Ordering::SeqCst);
        });
    }
    while done.load(Ordering::SeqCst) < n {
        sleep_or_stop(Duration::from_millis(20))?;
    }
    Ok(())
}

// ------------------------------------------------------------------- vLLM --

pub fn check_gpu() -> Result<(), String> {
    let gpu = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    if gpu.is_empty() || gpu.contains(',') {
        return Err("STOP: set CUDA_VISIBLE_DEVICES to exactly one GPU".into());
    }
    let allowed = std::env::var("HEIDTRACE_ALLOWED_GPUS").unwrap_or_default();
    if !allowed.trim().is_empty() && !allowed.split_whitespace().any(|g| g == gpu) {
        return Err(format!("STOP: GPU {gpu} is not in HEIDTRACE_ALLOWED_GPUS"));
    }
    Ok(())
}

/// The settings shared by `session` and `serve`.
pub struct Vllm<'a> {
    pub out: &'a std::path::Path,
    pub mode: &'a str,
    pub model: &'a str,
    pub port: u16,
    pub start_timeout: u64,
    pub args: &'a [String],
    pub server: &'a Server,
}

pub fn start_vllm(o: &Vllm) -> Result<Child, String> {
    let log = File::create(o.out.join("vllm.log")).map_err(|e| e.to_string())?;
    let s = o.server;
    let mut cmd = Command::new("vllm");
    cmd.args(["serve", o.model, "--dtype", &s.dtype])
        .args(["--max-model-len", &s.max_model_len.to_string()])
        .args([
            "--gpu-memory-utilization",
            &s.gpu_memory_utilization.to_string(),
        ])
        .args(["--port", &o.port.to_string()]);
    if o.mode == "eager" {
        cmd.arg("--enforce-eager");
    }
    cmd.args(o.args);
    if std::env::var_os("VLLM_NO_USAGE_STATS").is_none() {
        cmd.env("VLLM_NO_USAGE_STATS", "1");
    }
    // The device probes attach to the Triton attention kernels, so a profile
    // pins the backend. An explicit VLLM_ATTENTION_BACKEND still wins.
    if let Some(b) = &s.attention_backend {
        if std::env::var_os("VLLM_ATTENTION_BACKEND").is_none() {
            cmd.env("VLLM_ATTENTION_BACKEND", b);
        }
    }
    // Only vLLM gets the bpftime agent; scripts/run.sh passes it here with
    // TARGET_SETS_PRELOAD=1.
    match std::env::var("BPFTIME_PRELOAD") {
        Ok(p) if !p.is_empty() => {
            cmd.env("LD_PRELOAD", p);
        }
        _ => {}
    }
    cmd.stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log)
        .process_group(0); // its own group, so it can be stopped as a whole
    cmd.spawn().map_err(|e| format!("cannot start vllm: {e}"))
}

pub fn wait_ready(o: &Vllm, child: &mut Child) -> Result<(), String> {
    let end = Instant::now() + Duration::from_secs(o.start_timeout);
    while Instant::now() < end {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "vLLM exited during start-up ({status}), see vllm.log"
            ));
        }
        if health(o.port) {
            return Ok(());
        }
        sleep_or_stop(Duration::from_secs(2))?;
    }
    Err("vLLM did not become ready".into())
}

pub fn stop_vllm(child: &mut Child) {
    if matches!(child.try_wait(), Ok(None)) {
        sys::kill_group(child.id(), sys::SIGINT);
        let end = Instant::now() + Duration::from_secs(60);
        while Instant::now() < end {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        sys::kill_group(child.id(), sys::SIGKILL);
        let _ = child.wait();
    }
}

pub fn check_mode(mode: &str) -> Result<(), String> {
    if mode != "graph" && mode != "eager" {
        return Err(format!("--mode must be graph or eager, not {mode:?}"));
    }
    Ok(())
}

pub fn catch_signals() {
    sys::catch_signals();
}

pub fn stopped() -> bool {
    sys::stopped()
}

pub fn run(o: Options) -> Result<(), String> {
    check_mode(&o.mode)?;
    check_gpu()?;
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    sys::catch_signals();
    let v = Vllm {
        out: &o.out,
        mode: &o.mode,
        model: &o.model,
        port: o.port,
        start_timeout: o.start_timeout,
        args: &o.vllm_args,
        server: &o.server,
    };

    let mut marks: Vec<(&str, String)> = vec![("mode", quote(&o.mode)), ("model", quote(&o.model))];
    if let Some(p) = &o.profile {
        marks.push(("profile", quote(p)));
    }
    marks.push(("t_launch_ns", now().to_string()));
    let t_launch = Instant::now();
    let mut child = start_vllm(&v)?;
    marks.push(("vllm_pid", child.id().to_string()));
    let results = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(o.model.clone());

    let outcome = (|| -> Result<(), String> {
        wait_ready(&v, &mut child)?;
        marks.push(("t_ready_ns", now().to_string()));
        println!("vLLM ready after {:.0} s", t_launch.elapsed().as_secs_f64());

        marks.push(("t_sequential_ns", now().to_string()));
        for i in 0..o.sequential {
            run_phase(
                o.port,
                &model,
                vec![(format!("s{i}"), o.max_tokens)],
                Duration::ZERO,
                &results,
            )?;
        }
        marks.push(("t_burst_ns", now().to_string()));
        let burst = (0..o.burst)
            .map(|i| (format!("b{i}"), o.max_tokens))
            .collect();
        run_phase(o.port, &model, burst, Duration::ZERO, &results)?;
        marks.push(("t_staggered_ns", now().to_string()));
        let staggered = (0..o.staggered)
            .map(|i| (format!("g{i}"), o.max_tokens + 8 * i as u32))
            .collect();
        run_phase(
            o.port,
            &model,
            staggered,
            Duration::from_millis(o.stagger_ms),
            &results,
        )?;
        marks.push(("t_requests_end_ns", now().to_string()));
        Ok(())
    })();

    stop_vllm(&mut child);
    marks.push(("t_stopped_ns", now().to_string()));

    let mut records = std::mem::take(&mut *results.lock().unwrap_or_else(|e| e.into_inner()));
    records.sort_by_key(|r| r.t_start_ns);
    let body: Vec<String> = records
        .iter()
        .map(|r| format!(" {}", r.to_json()))
        .collect();
    write(
        &o.out.join("requests.json"),
        &format!("[\n{}\n]\n", body.join(",\n")),
    )?;
    let m: Vec<String> = marks
        .iter()
        .map(|(k, v)| format!(" \"{k}\": {v}"))
        .collect();
    write(
        &o.out.join("marks.json"),
        &format!("{{\n{}\n}}\n", m.join(",\n")),
    )?;
    outcome?;

    let ok = records.iter().filter(|r| r.ok()).count();
    println!("requests ok: {ok} of {}", records.len());
    for r in &records {
        let show = |v: Option<String>| v.unwrap_or_else(|| "None".into());
        println!(
            "  {:>4} port {} status {} chunks {} tokens {}",
            r.id,
            show(r.local_port.map(|v| v.to_string())),
            show(r.http_status.map(|v| v.to_string())),
            show(r.content_chunks.map(|v| v.to_string())),
            show(r.completion_tokens.map(|v| v.to_string()))
        );
    }
    if ok == records.len() {
        Ok(())
    } else {
        Err(format!(
            "{} of {} requests failed",
            records.len() - ok,
            records.len()
        ))
    }
}

pub fn write(path: &std::path::Path, text: &str) -> Result<(), String> {
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_stream() {
        let mut rec = Record::default();
        let mut sse = Sse {
            buf: Vec::new(),
            content: 0,
            pieces: Vec::new(),
        };
        let body = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}],\"usage\":null}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"1\"}}],\"usage\":null}\n",
            "\ndata: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n"
        );
        // split in the middle of a line, as chunk boundaries can do
        let (a, b) = body.as_bytes().split_at(70);
        assert!(!sse.feed(a, 1, &mut rec));
        assert!(sse.feed(b, 2, &mut rec));
        assert_eq!(sse.content, 1);
        assert_eq!(rec.chunks_ns, vec![2]);
        assert_eq!(rec.completion_tokens, Some(1));
        assert_eq!(rec.server_id.as_deref(), Some("chatcmpl-1"));
        assert_eq!(rec.t_done_ns, Some(2));
        assert_eq!(sse.pieces, vec!["1".to_string()]);
    }

    #[test]
    fn writes_json_that_reads_back() {
        let rec = Record {
            id: "s\"0".into(),
            max_tokens: 32,
            chunks_ns: vec![5, 6],
            local_port: Some(4000),
            ..Default::default()
        };
        let v = json::parse(&rec.to_json()).unwrap();
        assert_eq!(v.get("id").unwrap().as_str(), Some("s\"0"));
        assert_eq!(v.get("chunks_ns").unwrap().as_array().unwrap().len(), 2);
        assert!(v.get("error").is_none());
    }
}
