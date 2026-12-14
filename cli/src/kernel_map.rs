//! `heidtrace kernel-map`: which GPU kernels of an inference stack can carry
//! a device probe on this GPU.
//!
//! A device probe needs the PTX of the kernel (see `fatbin.rs`). This command
//! reads the fat binaries of every CUDA library in a Python environment
//! (PyTorch, cuBLAS, cuDNN, NCCL, vLLM, FlashAttention, ...) and the PTX files
//! in the Triton cache, and says for each one whether it ships PTX that can
//! be compiled for the GPU in front of it. It needs no CUDA toolkit, no
//! bpftime, and no root, so it is the quickest result anyone can contribute
//! for a GPU we have not seen: `heidtrace kernel-map --markdown map.md`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use ratatui::style::{Color, Style};

use crate::event::read_mangled;
use crate::fatbin::{cubin_kernels, ptx_info, ptx_runs_on, Kind, Lib};
use crate::nvml::Nvml;
use crate::view::{c, cs, thousands, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

pub struct Options {
    pub paths: Vec<PathBuf>,
    pub python: Option<String>,
    pub triton: Option<PathBuf>,
    pub no_triton: bool,
    /// Target architecture number, e.g. 75. Taken from the GPU when unset.
    pub arch: Option<u32>,
    pub kernels: bool,
    pub grep: Option<String>,
    pub markdown: Option<PathBuf>,
    pub unicode: bool,
    pub color: Option<bool>,
}

#[derive(Default)]
struct Row {
    name: String,
    size: u64,
    sass: BTreeSet<u32>,
    ptx: BTreeSet<u32>,
    /// Kernels whose PTX can be compiled for the target, with the PTX target.
    usable: BTreeMap<String, String>,
    /// SASS the driver can run as is on the target (same major version).
    native: bool,
    /// Kernels in the SASS the driver would pick (or the newest SASS).
    total: Option<usize>,
    note: Option<String>,
}

impl Row {
    fn verdict(&self, gpu: u32) -> (String, bool) {
        if let Some(n) = &self.note {
            return (n.clone(), false);
        }
        if !self.usable.is_empty() {
            return (
                format!(
                    "yes, {} kernel{}",
                    thousands(self.usable.len() as u64),
                    if self.usable.len() == 1 { "" } else { "s" }
                ),
                true,
            );
        }
        match self.ptx.iter().next_back() {
            None => ("no, no PTX".into(), false),
            Some(_) => {
                let list: Vec<String> = self.ptx.iter().map(|a| format!("{a}")).collect();
                let over = self.ptx.iter().all(|a| *a > gpu);
                if over {
                    (
                        format!("no, PTX only for newer GPUs ({})", list.join(" ")),
                        false,
                    )
                } else {
                    (format!("no usable PTX ({})", list.join(" ")), false)
                }
            }
        }
    }
}

fn arch_list(set: &BTreeSet<u32>) -> String {
    if set.is_empty() {
        "-".into()
    } else {
        set.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
    }
}

fn total(r: &Row) -> String {
    match r.total {
        Some(n) => thousands(n as u64),
        None if !r.usable.is_empty() => thousands(r.usable.len() as u64),
        None => "-".into(),
    }
}

fn human(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.0} MB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{:.0} KB", b as f64 / 1024.0)
    }
}

/// Every shared library under `root`, following no symlinks.
fn libraries(root: &Path, out: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>) {
    let Ok(meta) = fs::symlink_metadata(root) else {
        return;
    };
    if meta.is_file() {
        if let Ok(p) = root.canonicalize() {
            if seen.insert(p.clone()) {
                out.push(root.to_path_buf());
            }
        }
        return;
    }
    if !meta.is_dir() {
        return;
    }
    let Ok(rd) = fs::read_dir(root) else { return };
    let mut items: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    items.sort();
    for p in items {
        let Ok(m) = fs::symlink_metadata(&p) else {
            continue;
        };
        if m.is_dir() {
            libraries(&p, out, seen);
        } else if m.is_file() {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            if (name.ends_with(".so") || name.contains(".so.")) && m.len() > 4096 {
                if let Ok(c) = p.canonicalize() {
                    if seen.insert(c) {
                        out.push(p);
                    }
                }
            }
        }
    }
}

fn site_packages(python: &str) -> Result<Vec<PathBuf>, String> {
    let out = Command::new(python)
        .args([
            "-c",
            "import site,sys\nfor p in site.getsitepackages()+[site.getusersitepackages()]: print(p)",
        ])
        .output()
        .map_err(|e| format!("cannot run {python}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{python} could not list its site-packages"));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .collect())
}

fn triton_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("TRITON_CACHE_DIR") {
        return Some(PathBuf::from(d));
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".triton/cache"))
}

fn scan_lib(path: &Path, label: String, gpu: u32) -> Option<Row> {
    let lib = match Lib::open(path) {
        Ok(Some(l)) => l,
        Ok(None) => return None,
        Err(e) => {
            return Some(Row {
                name: label,
                note: Some(e),
                ..Row::default()
            })
        }
    };
    let mut row = Row {
        name: label,
        size: lib.size,
        ..Row::default()
    };
    for e in &lib.entries {
        match e.kind {
            Kind::Sass => {
                row.sass.insert(e.arch);
                if e.arch / 10 == gpu / 10 && e.arch <= gpu {
                    row.native = true;
                }
            }
            Kind::Ptx => {
                row.ptx.insert(e.arch);
                if e.arch > gpu {
                    continue; // cannot run here, do not decompress it
                }
                let Some(bytes) = lib.payload(e) else {
                    row.note.get_or_insert("PTX could not be read".into());
                    continue;
                };
                let text = String::from_utf8_lossy(&bytes);
                let info = ptx_info(&text);
                let target = if info.target.is_empty() {
                    format!("sm_{}", e.arch)
                } else {
                    info.target
                };
                if ptx_runs_on(&target, gpu) {
                    for k in info.kernels {
                        row.usable.entry(k).or_insert_with(|| target.clone());
                    }
                }
            }
            Kind::Other(_) => {}
        }
    }
    // Count the kernels in the SASS the driver would load here, or in the
    // newest SASS when none fits.
    let pick = row
        .sass
        .iter()
        .copied()
        .filter(|a| a / 10 == gpu / 10 && *a <= gpu)
        .max()
        .or_else(|| row.sass.iter().copied().max());
    if let Some(arch) = pick {
        let mut names: BTreeSet<String> = BTreeSet::new();
        for e in lib
            .entries
            .iter()
            .filter(|e| e.kind == Kind::Sass && e.arch == arch)
        {
            if let Some(cubin) = lib.payload(e) {
                names.extend(cubin_kernels(&cubin));
            }
        }
        row.total = Some(names.len());
    }
    Some(row)
}

fn scan_triton(dir: &Path, gpu: u32) -> Option<Row> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "ptx") {
                files.push(p);
            }
        }
    }
    if files.is_empty() {
        return None;
    }
    let mut row = Row {
        name: format!("Triton cache ({})", dir.display()),
        ..Row::default()
    };
    for f in files {
        let Ok(text) = fs::read_to_string(&f) else {
            continue;
        };
        row.size += text.len() as u64;
        let info = ptx_info(&text);
        let digits: String = info
            .target
            .trim_start_matches("sm_")
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(a) = digits.parse() {
            row.ptx.insert(a);
        }
        if ptx_runs_on(&info.target, gpu) {
            for k in info.kernels {
                row.usable.entry(k).or_insert_with(|| info.target.clone());
            }
        }
    }
    Some(row)
}

fn short(path: &Path, roots: &[PathBuf]) -> String {
    for r in roots {
        if let Ok(rest) = path.strip_prefix(r) {
            return rest.display().to_string();
        }
    }
    path.display().to_string()
}

pub fn run(o: Options) -> Result<(), String> {
    // ---- the target GPU
    let mut device = String::from("(given with --arch)");
    let gpu = match o.arch {
        Some(a) => a,
        None => {
            let nvml = Nvml::load().map_err(|e| format!("{e}; pass --arch to choose a GPU"))?;
            let idx = *nvml
                .visible()
                .first()
                .ok_or("no GPU visible; pass --arch")?;
            let d = nvml.device(idx)?;
            let (a, b) = d
                .info
                .cc
                .ok_or("NVML does not report the compute capability; pass --arch")?;
            device = format!("{} (GPU {idx})", d.info.name);
            (a * 10 + b) as u32
        }
    };

    // ---- what to scan
    let mut roots: Vec<PathBuf> = o.paths.clone();
    if roots.is_empty() {
        let python = o.python.clone().unwrap_or_else(|| "python".into());
        roots = site_packages(&python)?;
        if roots.is_empty() {
            return Err(format!("{python} has no site-packages directory"));
        }
    } else if let Some(py) = &o.python {
        roots.extend(site_packages(py)?);
    }
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for r in &roots {
        libraries(r, &mut files, &mut seen);
    }
    eprintln!(
        "scanning {} shared libraries for sm_{gpu} ...",
        thousands(files.len() as u64)
    );
    let mut rows: Vec<Row> = files
        .iter()
        .filter_map(|f| scan_lib(f, short(f, &roots), gpu))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.size));
    if !o.no_triton {
        if let Some(dir) = o.triton.clone().or_else(triton_dir) {
            if let Some(r) = scan_triton(&dir, gpu) {
                rows.insert(0, r);
            }
        }
    }
    if rows.is_empty() {
        return Err("no library with GPU code found".into());
    }

    // ---- table
    let tty = std::io::stdout().is_terminal();
    let color = o.color.unwrap_or(tty);
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let green = Style::new().fg(Color::Green);
    let dim = Style::new().fg(Color::DarkGray);
    let table: Vec<Vec<Cell>> = rows
        .iter()
        .map(|r| {
            let (v, yes) = r.verdict(gpu);
            vec![
                c(&r.name),
                c(if r.size > 0 {
                    human(r.size)
                } else {
                    "-".into()
                }),
                c(arch_list(&r.sass)),
                c(arch_list(&r.ptx)),
                if r.native { c("yes") } else { cs("no", dim) },
                c(total(r)),
                if yes { cs(v, green) } else { cs(v, dim) },
            ]
        })
        .collect();
    let usable: usize = rows.iter().map(|r| r.usable.len()).sum();
    let all: usize = rows.iter().map(|r| r.total.unwrap_or(r.usable.len())).sum();
    let probeable = rows.iter().filter(|r| !r.usable.is_empty()).count();
    let mut lines = vec![look.title(
        "KERNEL MAP",
        &format!(
            "sm_{gpu} {device}: {probeable} of {} libraries, {} of about {} kernels can carry a device probe",
            rows.len(),
            thousands(usable as u64),
            thousands(all as u64)
        ),
    )];
    lines.extend(look.grid(
        &table,
        Some(&[
            "library",
            "size",
            "SASS for",
            "PTX for",
            "runs natively",
            "kernels",
            "device probe",
        ]),
        &[false, true, false, false, false, true, false],
    ));

    // ---- kernel list
    let pattern = o.grep.as_deref().map(str::to_lowercase);
    let mut listed: Vec<(String, String, String)> = Vec::new();
    if o.kernels || pattern.is_some() {
        for r in &rows {
            for (k, target) in &r.usable {
                let readable = read_mangled(k);
                if let Some(p) = &pattern {
                    if !k.to_lowercase().contains(p) && !readable.to_lowercase().contains(p) {
                        continue;
                    }
                }
                listed.push((r.name.clone(), readable, target.clone()));
            }
        }
        let t: Vec<Vec<Cell>> = listed
            .iter()
            .take(400)
            .map(|(l, k, t)| vec![c(k.chars().take(90).collect::<String>()), c(t), c(l)])
            .collect();
        lines.push(look.title(
            "PROBE-ABLE KERNELS",
            &format!(
                "{}{}",
                thousands(listed.len() as u64),
                if listed.len() > 400 {
                    ", first 400 shown"
                } else {
                    ""
                }
            ),
        ));
        lines.extend(look.grid(
            &t,
            Some(&["kernel", "PTX", "library"]),
            &[false, false, false],
        ));
    }
    print!("{}", to_ansi(&lines, color));

    // ---- markdown for an issue or the docs
    if let Some(path) = &o.markdown {
        let mut md = String::new();
        md.push_str(&format!("# Kernel map for sm_{gpu}\n\nGPU: {device}  \n"));
        if let Ok(n) = Nvml::load() {
            md.push_str(&format!(
                "Driver: {}, CUDA {}  \n",
                n.driver().unwrap_or_default(),
                n.cuda().unwrap_or_default()
            ));
        }
        md.push_str(&format!(
            "heidtrace {}\n\n{probeable} of {} libraries, {usable} of about {all} kernels can carry a device probe.\n\n",
            env!("CARGO_PKG_VERSION"),
            rows.len(),
        ));
        md.push_str(
            "| library | size | SASS for | PTX for | runs natively | kernels | device probe |\n",
        );
        md.push_str("|---|--:|---|---|---|--:|---|\n");
        for r in &rows {
            let (v, _) = r.verdict(gpu);
            md.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |\n",
                r.name,
                if r.size > 0 {
                    human(r.size)
                } else {
                    "-".into()
                },
                arch_list(&r.sass),
                arch_list(&r.ptx),
                if r.native { "yes" } else { "no" },
                total(r),
                v
            ));
        }
        if !listed.is_empty() {
            md.push_str("\n## Probe-able kernels\n\n| kernel | PTX | library |\n|---|---|---|\n");
            for (l, k, t) in &listed {
                md.push_str(&format!("| `{k}` | {t} | `{l}` |\n"));
            }
        }
        fs::File::create(path)
            .and_then(|mut f| f.write_all(md.as_bytes()))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}
