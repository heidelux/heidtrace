//! heidtrace: live view and timeline analysis for host-events traces.

mod event;
mod json;
mod session;
mod timeline;
mod top;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
heidtrace: request-level GPU tracing for LLM inference servers

Usage:
  heidtrace session --out <dir> [options]  start vLLM and send a fixed set of streaming requests
  heidtrace top <probe.out> [options]      live view of a host-events trace
  heidtrace timeline <run-dir>             per-iteration and per-request tables

Options for session:
  --mode graph|eager   CUDA Graph mode or --enforce-eager (default graph)
  --model NAME         model to serve (default Qwen/Qwen2.5-1.5B-Instruct)
  --port N             server port (default 18010)
  --sequential N       requests one after another (default 4)
  --burst N            requests at the same time (default 8)
  --staggered N        requests started every --stagger-ms (default 8)
  --stagger-ms N       gap between staggered requests (default 150)
  --max-tokens N       output tokens, +8 per staggered request (default 32)
  --start-timeout S    seconds to wait for vLLM (default 900)
  --vllm-arg ARG       extra argument for vllm serve, can be repeated
  The session writes vllm.log, requests.json, and marks.json to --out.
  Under a probe, run it with TARGET_SETS_PRELOAD=1 so only vLLM gets the agent.

Options for top:
  --replay          play a finished trace in its own time, skipping start-up
  --speed X         replay speed factor (default 1, keys + and - change it)
  --interval S      refresh period in seconds (default 0.5)
  --window S        averaging window in seconds (default 1)
  --unicode         draw tables with box-drawing characters instead of ASCII
  --plain           print frames one after another instead of a full screen
  --color, --no-color
                    force colors on or off (default: on in a terminal)

Keys in the live view: q quit, p pause, + faster, - slower (replay only).

timeline reads <run-dir>/probe.out and <run-dir>/session/{marks,requests}.json
and writes iterations.csv, requests.csv, and report.md to <run-dir>/analysis/.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("heidtrace: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("session") => session::run(session_options(&args[1..])?),
        Some("top") => top::run(top_options(&args[1..])?),
        Some("timeline") => match &args[1..] {
            [dir] => timeline::run(&PathBuf::from(dir)),
            _ => Err(format!("timeline takes one run directory\n\n{USAGE}")),
        },
        Some("-V") | Some("--version") => {
            println!("heidtrace {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("-h") | Some("--help") | Some("help") | None => {
            print!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

fn top_options(args: &[String]) -> Result<top::Options, String> {
    let mut o = top::Options {
        file: PathBuf::new(),
        interval: 0.5,
        window: 1.0,
        replay: false,
        speed: 1.0,
        plain: false,
        unicode: false,
        color: None,
    };
    let mut it = args.iter();
    let number = |name: &str, v: Option<&String>| -> Result<f64, String> {
        v.ok_or(format!("{name} needs a value"))?
            .parse::<f64>()
            .ok()
            .filter(|x| *x > 0.0)
            .ok_or(format!("{name} needs a positive number"))
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--replay" => o.replay = true,
            "--plain" => o.plain = true,
            "--unicode" => o.unicode = true,
            "--ascii" => o.unicode = false,
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            "--speed" => o.speed = number("--speed", it.next())?,
            "--interval" => o.interval = number("--interval", it.next())?,
            "--window" => o.window = number("--window", it.next())?,
            s if s.starts_with('-') => return Err(format!("unknown option {s}\n\n{USAGE}")),
            s if o.file.as_os_str().is_empty() => o.file = PathBuf::from(s),
            s => return Err(format!("unexpected argument {s}")),
        }
    }
    if o.file.as_os_str().is_empty() {
        return Err(format!("top needs a probe.out file\n\n{USAGE}"));
    }
    Ok(o)
}

fn session_options(args: &[String]) -> Result<session::Options, String> {
    let mut o = session::Options::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        let int = |v: String| v.parse::<u64>().map_err(|_| format!("{a} needs a whole number"));
        match a.as_str() {
            "--out" => o.out = PathBuf::from(value()?),
            "--mode" => o.mode = value()?,
            "--model" => o.model = value()?,
            "--port" => o.port = int(value()?)?.try_into().map_err(|_| "--port is too large")?,
            "--sequential" => o.sequential = int(value()?)? as usize,
            "--burst" => o.burst = int(value()?)? as usize,
            "--staggered" => o.staggered = int(value()?)? as usize,
            "--stagger-ms" => o.stagger_ms = int(value()?)?,
            "--max-tokens" => o.max_tokens = int(value()?)? as u32,
            "--start-timeout" => o.start_timeout = int(value()?)?,
            "--vllm-arg" => o.vllm_args.push(value()?),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if o.out.as_os_str().is_empty() {
        return Err(format!("session needs --out\n\n{USAGE}"));
    }
    Ok(o)
}
