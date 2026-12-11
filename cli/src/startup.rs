//! `heidtrace startup`: time the start-up steps of a PyTorch and vLLM process,
//! without and with the bpftime agent.
//!
//! The steps run in one Python process, because `import torch` is the thing
//! being measured. Python prints a CLOCK_MONOTONIC time after each step and
//! this command turns them into durations. When `BPFTIME_PRELOAD` is set (by
//! `scripts/run.sh` with `TARGET_SETS_PRELOAD=1`), the process runs twice:
//! once without the agent and once with it preloaded.

use std::process::Command;

use crate::session::{check_gpu, now};

pub struct Options {
    pub python: String,
    pub vllm: bool,
}

const STEPS: &str = r#"
import sys, time
t = [time.monotonic_ns()]
import torch
t.append(time.monotonic_ns())
torch.zeros(1).cuda()
torch.cuda.synchronize()
t.append(time.monotonic_ns())
if sys.argv[1] == "1":
    import vllm
t.append(time.monotonic_ns())
print("heidtrace-startup", *t, flush=True)
"#;

const NAMES: [&str; 4] = [
    "python start",
    "import torch",
    "first CUDA tensor",
    "import vllm",
];

struct Result_ {
    secs: [f64; 4],
    warnings: usize,
}

fn measure(o: &Options, preload: Option<&str>) -> Result<Result_, String> {
    let mut cmd = Command::new(&o.python);
    cmd.args(["-c", STEPS, if o.vllm { "1" } else { "0" }]);
    cmd.env_remove("LD_PRELOAD");
    if let Some(p) = preload {
        cmd.env("LD_PRELOAD", p);
    }
    let t_spawn = now();
    let out = cmd
        .output()
        .map_err(|e| format!("cannot run {}: {e}", o.python))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let Some(line) = stdout.lines().find(|l| l.starts_with("heidtrace-startup ")) else {
        let tail: Vec<&str> = stderr.lines().rev().take(5).collect();
        return Err(format!(
            "{} failed ({}): {}",
            o.python,
            out.status,
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        ));
    };
    let t: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    if t.len() != 4 {
        return Err(format!("unexpected output {line:?}"));
    }
    let s = |a: u64, b: u64| b.saturating_sub(a) as f64 / 1e9;
    Ok(Result_ {
        secs: [
            s(t_spawn, t[0]),
            s(t[0], t[1]),
            s(t[1], t[2]),
            s(t[2], t[3]),
        ],
        warnings: (stdout.lines().chain(stderr.lines()))
            .filter(|l| l.contains("already registered"))
            .count(),
    })
}

pub fn run(o: Options) -> Result<(), String> {
    check_gpu()?;
    let preload = std::env::var("BPFTIME_PRELOAD")
        .ok()
        .filter(|p| !p.is_empty());
    eprintln!("measuring without the agent ...");
    let mut runs = vec![("no agent", measure(&o, None)?)];
    if let Some(p) = &preload {
        eprintln!("measuring with the agent preloaded (this can take minutes) ...");
        runs.push(("agent", measure(&o, Some(p))?));
    }

    print!("{:<20}", "step");
    for (name, _) in &runs {
        print!("{name:>12}");
    }
    println!();
    for (i, step) in NAMES.iter().enumerate() {
        if i == 3 && !o.vllm {
            continue;
        }
        print!("{step:<20}");
        for (_, r) in &runs {
            print!("{:>10.1} s", r.secs[i]);
        }
        println!();
    }
    print!("{:<20}", "agent warnings");
    for (_, r) in &runs {
        print!("{:>12}", r.warnings);
    }
    println!();
    if preload.is_none() {
        println!("(run under scripts/run.sh with TARGET_SETS_PRELOAD=1 to compare with the agent)");
    }
    Ok(())
}
