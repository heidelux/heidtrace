//! `heidtrace serve`: start vLLM with the session settings and keep it running
//! until Ctrl-C, so prompts can be sent by hand with `heidtrace chat`.
//!
//! Output in `--out`: `vllm.log` and `marks.json` (launch, ready, and stop
//! times). Under a probe, run it with `TARGET_SETS_PRELOAD=1` so only vLLM
//! gets the bpftime agent.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::json::quote;
use crate::session::{self, now, Server, Vllm};

pub struct Options {
    pub out: PathBuf,
    pub mode: String,
    pub model: String,
    pub port: u16,
    pub start_timeout: u64,
    pub vllm_args: Vec<String>,
    pub server: Server,
    /// The GPU profile the settings came from, recorded in marks.json.
    pub profile: Option<String>,
}

pub fn run(o: Options) -> Result<(), String> {
    session::check_mode(&o.mode)?;
    session::check_gpu()?;
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    session::catch_signals();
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
    let started = Instant::now();
    let mut child = session::start_vllm(&v)?;
    marks.push(("vllm_pid", child.id().to_string()));
    println!(
        "starting vLLM ({} mode, pid {}), log in {}",
        o.mode,
        child.id(),
        o.out.join("vllm.log").display()
    );

    let outcome = (|| -> Result<(), String> {
        session::wait_ready(&v, &mut child)?;
        marks.push(("t_ready_ns", now().to_string()));
        println!(
            "vLLM ready on port {} after {:.0} s, send prompts with: heidtrace chat --port {}",
            o.port,
            started.elapsed().as_secs_f64(),
            o.port
        );
        println!("press Ctrl-C to stop");
        loop {
            if session::stopped() {
                return Ok(());
            }
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("vLLM exited ({status}), see vllm.log"));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    })();

    session::stop_vllm(&mut child);
    marks.push(("t_stopped_ns", now().to_string()));
    let m: Vec<String> = marks
        .iter()
        .map(|(k, v)| format!(" \"{k}\": {v}"))
        .collect();
    session::write(
        &o.out.join("marks.json"),
        &format!("{{\n{}\n}}\n", m.join(",\n")),
    )?;
    println!("vLLM stopped");
    outcome
}
