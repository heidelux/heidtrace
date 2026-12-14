//! `heidtrace doctor`: check a machine for heidtrace and write a report to
//! attach to an issue.
//!
//! Nothing here changes the machine. The report covers the GPUs (from NVML),
//! the bpftime build (with CUDA attach and the `cuLaunchKernelEx` patch that
//! device probes on Triton kernels need), the inference stack in the Python
//! environment, the Triton PTX cache, and the leftovers a crashed run can
//! leave in `/tmp` and `/dev/shm`.

use std::ffi::{c_char, CStr};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use ratatui::style::{Color, Modifier, Style};

use crate::nvml::Nvml;
use crate::view::{c, cs, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

pub struct Options {
    pub python: String,
    pub markdown: Option<PathBuf>,
    pub unicode: bool,
    pub color: Option<bool>,
}

#[derive(Clone, Copy, PartialEq)]
enum Level {
    Ok,
    Info,
    Warn,
    Fail,
}

impl Level {
    fn word(self) -> &'static str {
        match self {
            Level::Ok => "ok",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Fail => "FAIL",
        }
    }
    fn style(self) -> Style {
        match self {
            Level::Ok => Style::new().fg(Color::Green),
            Level::Info => Style::new().fg(Color::DarkGray),
            Level::Warn => Style::new().fg(Color::Yellow),
            Level::Fail => Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
        }
    }
}

struct Check {
    group: &'static str,
    level: Level,
    what: String,
    detail: String,
}

#[derive(Default)]
struct Report {
    checks: Vec<Check>,
}

impl Report {
    fn add(
        &mut self,
        group: &'static str,
        level: Level,
        what: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.checks.push(Check {
            group,
            level,
            what: what.into(),
            detail: detail.into(),
        });
    }
}

extern "C" {
    fn gnu_get_libc_version() -> *const c_char;
}

fn read(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn system(r: &mut Report) {
    let g = "system";
    r.add(
        g,
        Level::Info,
        "kernel",
        read("/proc/sys/kernel/osrelease").unwrap_or_default(),
    );
    let libc = unsafe { CStr::from_ptr(gnu_get_libc_version()) }
        .to_string_lossy()
        .into_owned();
    r.add(g, Level::Info, "glibc", libc);
    let cpu = read("/proc/cpuinfo")
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|s| s.trim().to_string())
        })
        .unwrap_or_default();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    r.add(g, Level::Info, "CPU", format!("{cpu}, {cores} threads"));
    let wsl =
        read("/proc/sys/kernel/osrelease").is_some_and(|k| k.to_lowercase().contains("microsoft"));
    if wsl {
        r.add(
            g,
            Level::Warn,
            "WSL",
            "WSL works for gpu and kernel-map; uprobes and device probes are untested here",
        );
    }
    for (what, path) in [
        ("free disk, home", std::env::var("HOME").unwrap_or_default()),
        ("free disk, /tmp", "/tmp".into()),
    ] {
        if let Some(free) = free_bytes(&path) {
            let gib = free as f64 / (1u64 << 30) as f64;
            let level = if gib < 5.0 { Level::Warn } else { Level::Ok };
            r.add(g, level, what, format!("{gib:.1} GiB"));
        }
    }
}

fn free_bytes(path: &str) -> Option<u64> {
    #[repr(C)]
    struct Statvfs {
        bsize: u64,
        frsize: u64,
        blocks: u64,
        bfree: u64,
        bavail: u64,
        files: u64,
        ffree: u64,
        favail: u64,
        fsid: u64,
        flag: u64,
        namemax: u64,
        spare: [i32; 6],
    }
    extern "C" {
        fn statvfs(path: *const c_char, buf: *mut Statvfs) -> i32;
    }
    let c = std::ffi::CString::new(path).ok()?;
    let mut s: Statvfs = unsafe { std::mem::zeroed() };
    (unsafe { statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.bavail * s.frsize)
}

fn gpus(r: &mut Report) {
    let g = "GPU";
    let nvml = match Nvml::load() {
        Ok(n) => n,
        Err(e) => {
            r.add(g, Level::Fail, "NVML", e);
            return;
        }
    };
    r.add(
        g,
        Level::Ok,
        "driver",
        format!(
            "{}, CUDA {}",
            nvml.driver().unwrap_or_else(|| "?".into()),
            nvml.cuda().unwrap_or_else(|| "?".into())
        ),
    );
    let visible = nvml.visible();
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    for i in 0..nvml.count() {
        let Ok(d) = nvml.device(i) else { continue };
        let info = &d.info;
        let mark = if visible.contains(&i) {
            ""
        } else {
            " (not visible)"
        };
        r.add(
            g,
            Level::Info,
            format!("GPU {i}{mark}"),
            format!(
                "{}, {}, {} SMs, {:.0} GiB",
                info.name,
                info.sm().unwrap_or_else(|| "?".into()),
                info.sms()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "?".into()),
                info.mem_total as f64 / (1u64 << 30) as f64
            ),
        );
    }
    match cvd.as_deref() {
        Some(v) if !v.contains(',') && !v.is_empty() => {
            r.add(g, Level::Ok, "CUDA_VISIBLE_DEVICES", v.to_string())
        }
        Some(v) => r.add(
            g,
            Level::Warn,
            "CUDA_VISIBLE_DEVICES",
            format!("{v:?}: probes need exactly one GPU"),
        ),
        None => r.add(
            g,
            Level::Warn,
            "CUDA_VISIBLE_DEVICES",
            "unset: probes need exactly one GPU",
        ),
    }
    if let Ok(a) = std::env::var("HEIDTRACE_ALLOWED_GPUS") {
        let ok = cvd
            .as_deref()
            .is_some_and(|v| a.split_whitespace().any(|g| g == v));
        r.add(
            g,
            if ok { Level::Ok } else { Level::Fail },
            "HEIDTRACE_ALLOWED_GPUS",
            format!(
                "{a:?}{}",
                if ok {
                    ""
                } else {
                    ", CUDA_VISIBLE_DEVICES is not in it"
                }
            ),
        );
    }
}

fn bpftime(r: &mut Report) {
    let g = "bpftime";
    let src = std::env::var("BPFTIME_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("bpftime")
        });
    if !src.is_dir() {
        r.add(
            g,
            Level::Fail,
            "source",
            format!("{} not found (set BPFTIME_SRC)", src.display()),
        );
        return;
    }
    let commit = Command::new("git")
        .args(["-C", &src.to_string_lossy(), "rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "?".into());
    r.add(
        g,
        Level::Info,
        "source",
        format!("{} at {commit}", src.display()),
    );
    let build = std::env::var("BPFTIME_BUILD")
        .map(PathBuf::from)
        .unwrap_or_else(|_| src.join("build"));
    for (what, rel) in [
        ("agent", "runtime/agent/libbpftime-agent.so"),
        (
            "syscall server",
            "runtime/syscall-server/libbpftime-syscall-server.so",
        ),
    ] {
        let p = build.join(rel);
        if p.is_file() {
            r.add(g, Level::Ok, what, p.display().to_string());
        } else {
            r.add(g, Level::Fail, what, format!("{} missing", p.display()));
        }
    }
    let cache = fs::read_to_string(build.join("CMakeCache.txt")).unwrap_or_default();
    let on = |key: &str| {
        cache
            .lines()
            .find(|l| l.starts_with(key))
            .map(|l| l.ends_with("=ON") || l.ends_with("=1") || l.ends_with("=TRUE"))
    };
    match on("BPFTIME_ENABLE_CUDA_ATTACH") {
        Some(true) => r.add(g, Level::Ok, "CUDA attach", "enabled"),
        Some(false) => r.add(
            g,
            Level::Fail,
            "CUDA attach",
            "disabled: device probes cannot run",
        ),
        None => r.add(g, Level::Warn, "CUDA attach", "unknown (no CMakeCache.txt)"),
    }
    match on("BPFTIME_LLVM_JIT") {
        Some(true) => r.add(g, Level::Ok, "LLVM JIT", "enabled"),
        Some(false) => r.add(g, Level::Warn, "LLVM JIT", "disabled"),
        None => {}
    }
    // The patch adds a cuLaunchKernelEx hook next to cuLaunchKernel.
    let patched = walk_contains(
        &src.join("attach/nv_attach_impl"),
        "cuda_driver_function__cuLaunchKernelEx",
    );
    r.add(
        g,
        if patched { Level::Ok } else { Level::Warn },
        "cuLaunchKernelEx hook",
        if patched {
            "present (Triton kernels can be probed)"
        } else {
            "missing: apply patches/bpftime-cuLaunchKernelEx.patch for Triton kernels"
        },
    );
}

fn walk_contains(dir: &Path, needle: &str) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if walk_contains(&p, needle) {
                return true;
            }
        } else if p
            .extension()
            .is_some_and(|x| x == "cpp" || x == "hpp" || x == "h")
            && fs::read_to_string(&p).is_ok_and(|t| t.contains(needle))
        {
            return true;
        }
    }
    false
}

const VERSIONS: &str = r#"
import sys
from importlib import metadata
print("python", sys.version.split()[0])
for p in ["torch", "triton", "vllm", "sglang", "flashinfer-python", "flash-attn", "xformers", "uvloop", "transformers"]:
    try:
        print(p, metadata.version(p))
    except Exception:
        pass
"#;

fn python(r: &mut Report, py: &str) {
    let g = "Python";
    let out = match Command::new(py).args(["-c", VERSIONS]).output() {
        Ok(o) if o.status.success() => o,
        _ => {
            r.add(
                g,
                Level::Warn,
                "interpreter",
                format!("{py} not found (use --python)"),
            );
            return;
        }
    };
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((name, v)) = line.split_once(' ') {
            r.add(g, Level::Info, name.to_string(), v.to_string());
        }
    }
    let ptx = triton_ptx();
    match ptx {
        Some((dir, n)) if n > 0 => r.add(
            g,
            Level::Ok,
            "Triton PTX cache",
            format!("{n} files in {}", dir.display()),
        ),
        Some((dir, _)) => r.add(
            g,
            Level::Warn,
            "Triton PTX cache",
            format!(
                "empty ({}): run the server once without the agent",
                dir.display()
            ),
        ),
        None => {}
    }
    if let Ok(d) = std::env::var("BPFTIME_CUDA_LATE_PTX_DIR") {
        r.add(g, Level::Info, "BPFTIME_CUDA_LATE_PTX_DIR", d);
    }
}

fn triton_ptx() -> Option<(PathBuf, usize)> {
    let dir = std::env::var("TRITON_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".triton/cache")))
        .ok()?;
    let mut n = 0;
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "ptx") {
                n += 1;
            }
        }
    }
    Some((dir, n))
}

fn leftovers(r: &mut Report) {
    let g = "leftovers";
    let user = std::env::var("USER").unwrap_or_default();
    let fatbin = fs::read_dir("/tmp")
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("bpftime-fatbin-work.")
                })
                .filter(|e| owned(&e.path()))
                .count()
        })
        .unwrap_or(0);
    r.add(
        g,
        if fatbin == 0 { Level::Ok } else { Level::Warn },
        "/tmp/bpftime-fatbin-work.*",
        if fatbin == 0 {
            "none of yours".to_string()
        } else {
            format!("{fatbin} of yours: remove them, they can be very large")
        },
    );
    let shm = fs::read_dir("/dev/shm")
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    n.starts_with("bpftime") && (user.is_empty() || n.contains(&user))
                })
                .count()
        })
        .unwrap_or(0);
    r.add(
        g,
        if shm == 0 { Level::Ok } else { Level::Warn },
        "/dev/shm bpftime maps",
        if shm == 0 {
            "none of yours".to_string()
        } else {
            format!("{shm} of yours left by an earlier run")
        },
    );
}

fn owned(p: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    extern "C" {
        fn getuid() -> u32;
    }
    fs::metadata(p).is_ok_and(|m| m.uid() == unsafe { getuid() })
}

pub fn run(o: Options) -> Result<(), String> {
    let mut r = Report::default();
    system(&mut r);
    gpus(&mut r);
    bpftime(&mut r);
    python(&mut r, &o.python);
    leftovers(&mut r);

    let color = o.color.unwrap_or(std::io::stdout().is_terminal());
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let bold = Style::new().add_modifier(Modifier::BOLD);
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let mut last = "";
    for ch in &r.checks {
        rows.push(vec![
            if ch.group != last {
                cs(ch.group, bold)
            } else {
                c("")
            },
            cs(ch.level.word(), ch.level.style()),
            c(&ch.what),
            c(&ch.detail),
        ]);
        last = ch.group;
    }
    let fails = r.checks.iter().filter(|c| c.level == Level::Fail).count();
    let warns = r.checks.iter().filter(|c| c.level == Level::Warn).count();
    let mut lines = vec![look.title(
        "HEIDTRACE DOCTOR",
        &format!(
            "heidtrace {}: {fails} failed, {warns} warnings",
            env!("CARGO_PKG_VERSION")
        ),
    )];
    lines.extend(look.grid(
        &rows,
        Some(&["", "", "check", "result"]),
        &[false, false, false, false],
    ));
    print!("{}", to_ansi(&lines, color));

    if let Some(path) = &o.markdown {
        let mut md = format!(
            "## heidtrace doctor\n\nheidtrace {}: {fails} failed, {warns} warnings\n\n| | | check | result |\n|---|---|---|---|\n",
            env!("CARGO_PKG_VERSION")
        );
        for ch in &r.checks {
            md.push_str(&format!(
                "| {} | {} | {} | {} |\n",
                ch.group,
                ch.level.word(),
                ch.what,
                ch.detail.replace('|', "\\|")
            ));
        }
        fs::File::create(path)
            .and_then(|mut f| f.write_all(md.as_bytes()))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}
