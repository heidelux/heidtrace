//! heidtrace: eBPF observability for LLM inference on the GPU. Run vLLM
//! sessions, watch the device and the engine live, map which kernels can be
//! probed, and analyse traces.

mod chat;
mod devprobe;
mod dl;
mod doctor;
mod event;
mod fatbin;
mod gpu;
mod json;
mod kernel_map;
mod launch_mix;
mod nvml;
mod profile;
mod serve;
mod session;
mod startup;
mod timeline;
mod toml;
mod top;
mod view;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
heidtrace: eBPF observability for LLM inference, inside the GPU and on the host

Usage:
  Look at a GPU (no probes, no root, any NVIDIA GPU):
  heidtrace gpu [options]                  live device counters: utilisation, memory, clocks, power, PCIe
  heidtrace kernel-map [paths] [options]   which kernels of the inference stack can carry a device probe
  heidtrace doctor [options]               check this machine for heidtrace and write a report
  heidtrace profile [list|show|new|kernels] [gpu]
                                           GPU profiles: the shared baseline and what each GPU changes

  Trace an inference server (under scripts/run.sh):
  heidtrace top <probe.out> [options]      live view of a trace: engine steps, requests, or GPU kernels
  heidtrace timeline <run-dir>             per-iteration and per-request tables
  heidtrace session --out <dir> [options]  start vLLM and send a fixed set of streaming requests
  heidtrace serve --out <dir> [options]    start vLLM and keep it running until Ctrl-C
  heidtrace chat [options] [prompt...]     send prompts to vLLM and print the streamed answers

  Check the probes:
  heidtrace launch-mix [options]           known mix of CUDA launches to check the probes
  heidtrace launch-mix --check <run-dir>   compare its counts with the launch-count probe
  heidtrace startup [options]              time import torch and CUDA start, with and without the agent

Options for gpu:
  --interval S         seconds between samples (default 1)
  --gpu N[,N]          NVML indices (default: CUDA_VISIBLE_DEVICES, or all)
  --once               print one snapshot and exit
  --csv FILE           write every sample with its CLOCK_MONOTONIC time
  --quiet              record only (needs --csv); stops on Ctrl-C or SIGTERM
  --no-pcie            skip PCIe throughput (each read takes about 20 ms)
  --plain, --unicode, --color, --no-color as for top

Options for kernel-map:
  [paths]              files or directories to scan (default: site-packages of --python)
  --python PATH        Python whose site-packages to scan (default python)
  --arch sm_XY         target architecture (default: the first visible GPU)
  --triton-cache DIR   Triton cache with .ptx files (default TRITON_CACHE_DIR or ~/.triton/cache)
  --no-triton          skip the Triton cache
  --kernels            list every kernel that can carry a device probe
  --grep TEXT          list only kernels whose name contains TEXT
  --markdown FILE      also write the map as Markdown, for an issue or the docs

Options for profile:
  list                 every profile in gpus/ and how it differs from the baseline
  show <gpu>           the merged settings and where each one comes from (--toml prints TOML)
  new <gpu>            create gpus/<gpu>/ for the GPU in this machine
  kernels <gpu>        the kernels its device probe attaches to, checked against kernel-map.md
  --write              with kernels: write them to probes/gpu-kernels/kernels.def (then make)
  --collect            with new: also write doctor.md and kernel-map.md into it
  --python PATH        with --collect: the Python of the inference stack
  --gpus DIR           the gpus/ directory (default: found from the current directory)

Options for doctor:
  --python PATH        Python of the inference stack (default python)
  --markdown FILE      also write the report as Markdown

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
  --profile GPU        start from gpus/<GPU>: model, dtype, attention backend, workload
  --gpus DIR           the gpus/ directory for --profile
  The session writes vllm.log, requests.json, and marks.json to --out.
  Under a probe, run it with TARGET_SETS_PRELOAD=1 so only vLLM gets the agent.

Options for serve:
  --out, --mode, --model, --port, --start-timeout, --vllm-arg as for session.
  serve writes vllm.log and marks.json to --out.

Options for chat:
  --port N             server port (default 18010)
  --model NAME         served model (default Qwen/Qwen2.5-1.5B-Instruct)
  --max-tokens N       answer length limit (default 96)
  --pause S            seconds to wait before each prompt given on the command line
  --log FILE           write every prompt and chunk with its CLOCK_MONOTONIC time
  Without prompts on the command line, chat reads one prompt per line.

Options for launch-mix:
  --warmup N           cuLaunchKernel calls before the graph is captured (default 3)
  --graph-kernels N    kernels captured in the CUDA graph (default 10)
  --eager N            cuLaunchKernel calls (default 100)
  --ex N               cuLaunchKernelEx calls (default 20)
  --replays N          cuGraphLaunch calls (default 50)

Options for startup:
  --python PATH        Python interpreter (default python)
  --no-vllm            skip import vllm

Options for top:
  --replay          play a finished trace in its own time, skipping start-up
  --speed X         replay speed factor (default 1, keys + and - change it)
  --interval S      refresh period in seconds (default 0.5)
  --window S        averaging window in seconds (default 1)
  --unicode         draw tables with box-drawing characters instead of ASCII
  --plain           print frames one after another instead of a full screen
  --color, --no-color
                    force colors on or off (default: on in a terminal)
  --frames MS       print one frame per MS of trace time, for recordings
  Kernel view (gpu-kernels traces):
  --grep TEXT       list only kernels whose short name, point, or name has every word of TEXT
  --sort KEY        order, block-time, kernel-time, kernel-p99, launches, or block-p99
  --total           totals since the probe started instead of rates over the window
  --summary         read the whole trace, print the totals of every kernel, and exit

Keys in the live view: q quit, p pause, + faster, - slower (replay only).
Kernel view keys: / search, s sort, up/down select, t window/total, a all details.
top shows the host view for host-events traces and the kernel view for
gpu-kernels traces. With a gpu.csv next to the trace (scripts/run.sh records
one), both add a line with the device counters at the same moment.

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
        Some("serve") => serve::run(serve_options(&args[1..])?),
        Some("chat") => chat::run(chat_options(&args[1..])?),
        Some("launch-mix") => launch_mix::run(launch_mix_options(&args[1..])?),
        Some("startup") => startup::run(startup_options(&args[1..])?),
        Some("gpu") => gpu::run(gpu_options(&args[1..])?),
        Some("profile") => profile::run(profile_options(&args[1..])?),
        Some("doctor") => doctor::run(doctor_options(&args[1..])?),
        Some("kernel-map") => kernel_map::run(kernel_map_options(&args[1..])?),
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
        frames: None,
        grep: String::new(),
        sort: devprobe::Sort::Order,
        total: false,
        summary: false,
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
            "--frames" => o.frames = Some(number("--frames", it.next())?),
            "--grep" => o.grep = it.next().ok_or("--grep needs a value")?.clone(),
            "--total" => o.total = true,
            "--summary" => o.summary = true,
            "--sort" => {
                let v = it.next().ok_or("--sort needs a value")?;
                o.sort = devprobe::Sort::parse(v).ok_or_else(|| {
                    let all: Vec<&str> = devprobe::SORTS.iter().map(|s| s.name()).collect();
                    format!("--sort takes one of {}", all.join(", "))
                })?;
            }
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
    // A profile sets the defaults; the other options override it.
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| {
                args.get(i + 1)
                    .cloned()
                    .ok_or(format!("{name} needs a value"))
            })
            .transpose()
    };
    if let Some(name) = flag("--profile")? {
        let root = profile::root(flag("--gpus")?.map(PathBuf::from).as_deref())?;
        profile::apply(&profile::load(&root, &name)?, &mut o)?;
    }
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        let int = |v: String| {
            v.parse::<u64>()
                .map_err(|_| format!("{a} needs a whole number"))
        };
        match a.as_str() {
            "--out" => o.out = PathBuf::from(value()?),
            "--mode" => o.mode = value()?,
            "--model" => o.model = value()?,
            "--port" => {
                o.port = int(value()?)?
                    .try_into()
                    .map_err(|_| "--port is too large")?
            }
            "--sequential" => o.sequential = int(value()?)? as usize,
            "--burst" => o.burst = int(value()?)? as usize,
            "--staggered" => o.staggered = int(value()?)? as usize,
            "--stagger-ms" => o.stagger_ms = int(value()?)?,
            "--max-tokens" => o.max_tokens = int(value()?)? as u32,
            "--start-timeout" => o.start_timeout = int(value()?)?,
            "--vllm-arg" => o.vllm_args.push(value()?),
            "--profile" | "--gpus" => {
                value()?;
            }
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if o.out.as_os_str().is_empty() {
        return Err(format!("session needs --out\n\n{USAGE}"));
    }
    Ok(o)
}

fn serve_options(args: &[String]) -> Result<serve::Options, String> {
    let s = session_options(args)?;
    Ok(serve::Options {
        out: s.out,
        mode: s.mode,
        model: s.model,
        port: s.port,
        start_timeout: s.start_timeout,
        vllm_args: s.vllm_args,
        server: s.server,
        profile: s.profile,
    })
}

fn chat_options(args: &[String]) -> Result<chat::Options, String> {
    let mut o = chat::Options {
        port: 18010,
        model: session::Options::default().model,
        max_tokens: 96,
        pause: 0.0,
        log: None,
        prompts: Vec::new(),
        color: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--port" => o.port = value()?.parse().map_err(|_| "--port needs a port number")?,
            "--model" => o.model = value()?,
            "--max-tokens" => {
                o.max_tokens = value()?
                    .parse()
                    .map_err(|_| "--max-tokens needs a whole number")?
            }
            "--pause" => {
                o.pause = value()?
                    .parse()
                    .map_err(|_| "--pause needs a number of seconds")?
            }
            "--log" => o.log = Some(PathBuf::from(value()?)),
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n\n{USAGE}")),
            s => o.prompts.push(s.to_string()),
        }
    }
    Ok(o)
}

fn launch_mix_options(args: &[String]) -> Result<launch_mix::Options, String> {
    let mut o = launch_mix::Options {
        warmup: 3,
        eager: 100,
        ex: 20,
        graph_kernels: 10,
        replays: 50,
        check: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        let int = |v: String| {
            v.parse::<u32>()
                .map_err(|_| format!("{a} needs a whole number"))
        };
        match a.as_str() {
            "--warmup" => o.warmup = int(value()?)?,
            "--graph-kernels" => o.graph_kernels = int(value()?)?,
            "--eager" => o.eager = int(value()?)?,
            "--ex" => o.ex = int(value()?)?,
            "--replays" => o.replays = int(value()?)?,
            "--check" => o.check = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    Ok(o)
}

fn gpu_options(args: &[String]) -> Result<gpu::Options, String> {
    let mut o = gpu::Options {
        interval: 1.0,
        once: false,
        csv: None,
        quiet: false,
        gpus: Vec::new(),
        pcie: true,
        plain: false,
        unicode: false,
        color: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--interval" => {
                o.interval = value()?
                    .parse::<f64>()
                    .ok()
                    .filter(|x| *x > 0.0)
                    .ok_or("--interval needs a positive number of seconds")?
            }
            "--once" => o.once = true,
            "--csv" => o.csv = Some(PathBuf::from(value()?)),
            "--quiet" => o.quiet = true,
            "--gpu" => {
                for g in value()?.split(',') {
                    o.gpus
                        .push(g.trim().parse().map_err(|_| "--gpu needs GPU numbers")?);
                }
            }
            "--no-pcie" => o.pcie = false,
            "--plain" => o.plain = true,
            "--unicode" => o.unicode = true,
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if o.quiet && o.csv.is_none() {
        return Err("gpu --quiet needs --csv".into());
    }
    Ok(o)
}

fn startup_options(args: &[String]) -> Result<startup::Options, String> {
    let mut o = startup::Options {
        python: "python".into(),
        vllm: true,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--python" => o.python = it.next().cloned().ok_or("--python needs a path")?,
            "--no-vllm" => o.vllm = false,
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    Ok(o)
}

fn kernel_map_options(args: &[String]) -> Result<kernel_map::Options, String> {
    let mut o = kernel_map::Options {
        paths: Vec::new(),
        python: None,
        triton: None,
        no_triton: false,
        arch: None,
        kernels: false,
        grep: None,
        markdown: None,
        unicode: false,
        color: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--python" => o.python = Some(value()?),
            "--triton-cache" => o.triton = Some(PathBuf::from(value()?)),
            "--no-triton" => o.no_triton = true,
            "--arch" => {
                let v = value()?;
                let digits = v.trim_start_matches("sm_").trim_start_matches("compute_");
                o.arch = Some(
                    digits
                        .replace('.', "")
                        .parse()
                        .map_err(|_| "--arch needs an architecture such as sm_90 or 9.0")?,
                );
            }
            "--kernels" => o.kernels = true,
            "--grep" => o.grep = Some(value()?),
            "--markdown" => o.markdown = Some(PathBuf::from(value()?)),
            "--unicode" => o.unicode = true,
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n\n{USAGE}")),
            s => o.paths.push(PathBuf::from(s)),
        }
    }
    Ok(o)
}

fn doctor_options(args: &[String]) -> Result<doctor::Options, String> {
    let mut o = doctor::Options {
        python: "python".into(),
        markdown: None,
        unicode: false,
        color: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--python" => o.python = value()?,
            "--markdown" => o.markdown = Some(PathBuf::from(value()?)),
            "--unicode" => o.unicode = true,
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    Ok(o)
}

fn profile_options(args: &[String]) -> Result<profile::Options, String> {
    let mut o = profile::Options {
        action: profile::Action::List,
        gpus: None,
        unicode: false,
        color: None,
    };
    let mut words: Vec<String> = Vec::new();
    let mut as_toml = false;
    let mut collect = false;
    let mut write = false;
    let mut python = "python".to_string();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--gpus" => o.gpus = Some(PathBuf::from(value()?)),
            "--toml" => as_toml = true,
            "--collect" => collect = true,
            "--write" => write = true,
            "--python" => python = value()?,
            "--unicode" => o.unicode = true,
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n\n{USAGE}")),
            s => words.push(s.to_string()),
        }
    }
    o.action = match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] | ["list"] => profile::Action::List,
        ["kernels", name] => profile::Action::Kernels {
            name: name.to_string(),
            write,
        },
        ["show", name] => profile::Action::Show {
            name: name.to_string(),
            toml: as_toml,
        },
        ["new", name] => profile::Action::New {
            name: name.to_string(),
            collect,
            python,
        },
        _ => {
            return Err(format!(
                "profile takes list, show <gpu>, new <gpu>, or kernels <gpu>\n\n{USAGE}"
            ))
        }
    };
    Ok(o)
}
