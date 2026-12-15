//! GPU profiles: one shared baseline tracing setup, and one folder per GPU
//! that changes only what must differ on that GPU.
//!
//! ```text
//! gpus/
//!   baseline.toml          the reference setup: server, workload, probes, checks
//!   tesla-t4/gpu.toml      extends = "baseline", plus [gpu] and any overrides
//!   tesla-t4/kernel-map.md heidtrace kernel-map for this GPU
//!   tesla-t4/doctor.md     heidtrace doctor on the machine that ran it
//!   tesla-t4/results/      small summaries of runs
//! ```
//!
//! A profile is the baseline with the GPU's own keys laid over it. Keys in
//! `[gpu]`, `[notes]`, and `[status]` describe the GPU. Any other key that a
//! profile overrides is a deviation from the baseline: results that depend on
//! it are not directly comparable with other GPUs, and `profile show` and
//! `profile list` say so. `heidtrace session --profile <gpu>` and
//! `heidtrace serve --profile <gpu>` run with the merged settings.

use std::collections::HashSet;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::nvml::Nvml;
use crate::toml::{self, quote, Doc, Val};
use crate::view::{c, cs, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

pub const BASELINE: &str = "baseline";
/// Sections that describe the GPU rather than change the setup.
const DESCRIPTIVE: [&str; 3] = ["gpu", "notes", "status"];
/// How far a GPU got, in order.
pub const STATES: [&str; 5] = ["new", "mapped", "host", "device", "verified"];

/// The gpu.toml that `profile new` writes; `[gpu]` is filled from NVML.
const TEMPLATE_GPU: &str = r#"# heidtrace GPU profile. Everything not set here comes from ../baseline.toml.
# Override a baseline key only when this GPU needs it, and say why in [notes].
extends = "baseline"

[gpu]
name = ""
arch = "sm_XY"
sms = 0
memory_gib = 0
driver = ""

[status]
# new, mapped (kernel-map.md), host, device, verified (baseline checks pass)
state = "new"

[notes]

# Overrides, only what this GPU needs. For example:
# [server]
# model = "Qwen/Qwen2.5-7B-Instruct"
# dtype = "bfloat16"
# [device_probes]
# kernels = ["G1 attn2d kernel_unified_attention_2d"]
"#;

/// Where `profile kernels --write` puts the kernel list, from the repo root.
const KERNELS_DEF: &str = "probes/gpu-kernels/kernels.def";

pub struct Options {
    pub action: Action,
    pub gpus: Option<PathBuf>,
    pub unicode: bool,
    pub color: Option<bool>,
}

pub enum Action {
    List,
    Show {
        name: String,
        toml: bool,
    },
    New {
        name: String,
        collect: bool,
        python: String,
    },
    Kernels {
        name: String,
        write: bool,
    },
}

/// One kernel the device probe attaches to: `"G1 attn2d kernel_name"` in
/// `[device_probes] kernels`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeKernel {
    pub point: String,
    pub short: String,
    pub name: String,
}

pub fn parse_kernel(s: &str) -> Result<ProbeKernel, String> {
    let words: Vec<&str> = s.split_whitespace().collect();
    let [point, short, name] = words[..] else {
        return Err(format!(
            "device_probes.kernels entry {s:?} is not \"<point> <short> <kernel>\""
        ));
    };
    let ident = |x: &str| {
        !x.is_empty()
            && !x.starts_with(|c: char| c.is_ascii_digit())
            && x.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    if !(point.starts_with('G')
        && point[1..].chars().all(|c| c.is_ascii_digit())
        && point.len() > 1)
    {
        return Err(format!("{s:?}: the point must be G<number>, like G1"));
    }
    if !ident(short) || short.len() > 24 {
        return Err(format!(
            "{s:?}: the short name must be a C identifier of at most 24 characters"
        ));
    }
    if name.contains('"') || name.contains('\\') {
        return Err(format!(
            "{s:?}: the kernel name may not hold quotes or backslashes"
        ));
    }
    Ok(ProbeKernel {
        point: point.into(),
        short: short.into(),
        name: name.into(),
    })
}

/// kernels.def for the gpu-kernels probe.
pub fn kernels_def(profile: &str, ks: &[ProbeKernel]) -> String {
    let mut out = format!(
        "/* SPDX-License-Identifier: GPL-2.0 */\n\
         /* Kernels the gpu-kernels probe attaches to: K(short name, point, kernel).\n \
         * Written by `heidtrace profile kernels {profile} --write`. */\n"
    );
    for k in ks {
        out.push_str(&format!("K({}, {}, \"{}\")\n", k.short, k.point, k.name));
    }
    out
}

/// One key of a merged profile and the file it came from.
#[derive(Clone, Debug)]
pub struct Entry {
    pub key: String,
    pub value: Val,
    pub from: String,
}

#[derive(Debug)]
pub struct Profile {
    pub name: String,
    pub dir: PathBuf,
    /// The profile, then what it extends, down to the baseline.
    pub chain: Vec<String>,
    pub entries: Vec<Entry>,
    /// Keys a profile sets that the baseline does not know (likely typos).
    pub unknown: Vec<String>,
}

impl Profile {
    pub fn get(&self, key: &str) -> Option<&Val> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.value)
    }
    pub fn str(&self, key: &str) -> Option<String> {
        self.get(key).and_then(Val::as_str).map(str::to_string)
    }
    pub fn int(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(Val::as_int)
    }

    /// The kernels of `[device_probes] kernels`.
    pub fn kernels(&self) -> Result<Vec<ProbeKernel>, String> {
        let Some(v) = self.get("device_probes.kernels") else {
            return Ok(Vec::new());
        };
        let list = v
            .as_strs()
            .ok_or("device_probes.kernels must be a list of strings")?;
        let ks = list
            .iter()
            .map(|s| parse_kernel(s))
            .collect::<Result<Vec<_>, _>>()?;
        let mut seen = HashSet::new();
        for k in &ks {
            if !seen.insert(k.short.as_str()) {
                return Err(format!("device_probes.kernels names {} twice", k.short));
            }
        }
        Ok(ks)
    }

    /// Setup keys that differ from the baseline.
    pub fn deviations(&self) -> Vec<&Entry> {
        self.entries
            .iter()
            .filter(|e| e.from != BASELINE && !descriptive(&e.key))
            .collect()
    }

    /// What is wrong with a profile: keys the baseline does not know, a
    /// missing GPU description, or a state outside STATES.
    pub fn problems(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .unknown
            .iter()
            .map(|k| format!("{k} is not a baseline key (a typo?)"))
            .collect();
        if let Err(e) = self.kernels() {
            out.push(e);
        }
        if self.name == BASELINE {
            return out;
        }
        for k in ["gpu.name", "gpu.arch"] {
            match self.str(k) {
                Some(v) if !v.is_empty() && v != "sm_XY" => {}
                _ => out.push(format!("{k} is missing")),
            }
        }
        match self.str("status.state") {
            Some(s) if STATES.contains(&s.as_str()) => {}
            s => out.push(format!(
                "status.state is {}, not one of {}",
                s.map(|s| quote(&s)).unwrap_or_else(|| "missing".into()),
                STATES.join(", ")
            )),
        }
        out
    }
}

fn descriptive(key: &str) -> bool {
    let section = key.split('.').next().unwrap_or("");
    DESCRIPTIVE.contains(&section) || key == "extends"
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name != BASELINE
        && !name.starts_with('-')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

// ------------------------------------------------------------- loading --

/// The `gpus/` directory: `--gpus`, `HEIDTRACE_GPUS_DIR`, or the first
/// `gpus/baseline.toml` found from the current directory upwards.
pub fn root(given: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = given {
        return Ok(p.to_path_buf());
    }
    if let Ok(p) = std::env::var("HEIDTRACE_GPUS_DIR") {
        return Ok(PathBuf::from(p));
    }
    let mut dir = std::env::current_dir().map_err(|e| e.to_string())?;
    loop {
        let cand = dir.join("gpus");
        if cand.join("baseline.toml").is_file() {
            return Ok(cand);
        }
        if !dir.pop() {
            return Err(
                "no gpus/baseline.toml here or above; run from the heidtrace checkout, \
                 or pass --gpus DIR or set HEIDTRACE_GPUS_DIR"
                    .into(),
            );
        }
    }
}

fn read_doc(path: &Path) -> Result<Doc, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    toml::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn file_of(root: &Path, name: &str) -> PathBuf {
    if name == BASELINE {
        root.join("baseline.toml")
    } else {
        root.join(name).join("gpu.toml")
    }
}

pub fn load(root: &Path, name: &str) -> Result<Profile, String> {
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    let mut docs: Vec<(String, Doc)> = Vec::new();
    let mut cur = name.to_string();
    loop {
        if !seen.insert(cur.clone()) {
            return Err(format!("profile {name}: extends loops back to {cur}"));
        }
        let path = file_of(root, &cur);
        if !path.is_file() {
            return Err(if cur == name {
                format!(
                    "no profile {name:?} ({} missing); see heidtrace profile list",
                    path.display()
                )
            } else {
                format!("profile {name}: it extends {cur:?}, which does not exist")
            });
        }
        let doc = read_doc(&path)?;
        chain.push(cur.clone());
        let parent = if cur == BASELINE {
            None
        } else {
            Some(
                doc.get("extends")
                    .and_then(Val::as_str)
                    .unwrap_or(BASELINE)
                    .to_string(),
            )
        };
        docs.push((cur.clone(), doc));
        match parent {
            Some(p) => cur = p,
            None => break,
        }
    }
    // Lay each file over the one it extends, from the baseline up.
    let mut entries: Vec<Entry> = Vec::new();
    let mut unknown = Vec::new();
    let base_keys: HashSet<String> = docs
        .last()
        .map(|(_, d)| d.entries.iter().map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    for (from, doc) in docs.iter().rev() {
        for (k, v) in &doc.entries {
            // A status belongs to its own file: a GPU does not inherit the
            // baseline's "reference".
            if k == "extends" || (from == BASELINE && name != BASELINE && k.starts_with("status."))
            {
                continue;
            }
            if from != BASELINE && !descriptive(k) && !base_keys.contains(k) {
                unknown.push(k.clone());
            }
            match entries.iter_mut().find(|e| &e.key == k) {
                Some(e) => {
                    e.value = v.clone();
                    e.from = from.clone();
                }
                None => entries.push(Entry {
                    key: k.clone(),
                    value: v.clone(),
                    from: from.clone(),
                }),
            }
        }
    }
    Ok(Profile {
        name: name.to_string(),
        dir: file_of(root, name)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default(),
        chain,
        entries,
        unknown,
    })
}

/// Every profile folder under `root`, sorted.
pub fn names(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(root)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().join("gpu.toml").is_file())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| !n.starts_with('_'))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

// --------------------------------------------------------- use in a run --

/// Fill session settings from a profile. Options given on the command line
/// are applied afterwards and win.
pub fn apply(p: &Profile, o: &mut crate::session::Options) -> Result<(), String> {
    let int = |key: &str| -> Result<Option<u64>, String> {
        match p.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_int()
                .filter(|i| *i >= 0)
                .map(|i| Some(i as u64))
                .ok_or(format!("profile {}: {key} must be a whole number", p.name)),
        }
    };
    let text = |key: &str| -> Result<Option<String>, String> {
        match p.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(|s| Some(s.to_string()))
                .ok_or(format!("profile {}: {key} must be a string", p.name)),
        }
    };
    if let Some(v) = text("server.model")? {
        o.model = v;
    }
    if let Some(v) = text("server.mode")? {
        o.mode = v;
    }
    if let Some(v) = text("server.dtype")? {
        o.server.dtype = v;
    }
    if let Some(v) = int("server.max_model_len")? {
        o.server.max_model_len = v as u32;
    }
    if let Some(v) = p.get("server.gpu_memory_utilization") {
        o.server.gpu_memory_utilization =
            v.as_float()
                .filter(|x| *x > 0.0 && *x <= 1.0)
                .ok_or(format!(
                    "profile {}: server.gpu_memory_utilization must be in (0, 1]",
                    p.name
                ))?;
    }
    if let Some(v) = text("server.attention_backend")? {
        o.server.attention_backend = (!v.is_empty()).then_some(v);
    }
    if let Some(v) = p.get("server.vllm_args") {
        o.vllm_args = v.as_strs().ok_or(format!(
            "profile {}: server.vllm_args must be a list of strings",
            p.name
        ))?;
    }
    if let Some(v) = int("workload.sequential")? {
        o.sequential = v as usize;
    }
    if let Some(v) = int("workload.burst")? {
        o.burst = v as usize;
    }
    if let Some(v) = int("workload.staggered")? {
        o.staggered = v as usize;
    }
    if let Some(v) = int("workload.stagger_ms")? {
        o.stagger_ms = v;
    }
    if let Some(v) = int("workload.max_tokens")? {
        o.max_tokens = v as u32;
    }
    o.profile = Some(p.name.clone());
    Ok(())
}

// ----------------------------------------------------------------- views --

fn look(o: &Options) -> (Look, bool) {
    (
        Look {
            bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
        },
        o.color.unwrap_or(std::io::stdout().is_terminal()),
    )
}

fn list(o: &Options, root: &Path) -> Result<(), String> {
    let (look, color) = look(o);
    let dim = Style::new().fg(Color::DarkGray);
    let green = Style::new().fg(Color::Green);
    let yellow = Style::new().fg(Color::Yellow);
    let red = Style::new().fg(Color::Red);
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let base = load(root, BASELINE)?;
    let mut problems: Vec<String> = base
        .problems()
        .into_iter()
        .map(|m| format!("{BASELINE}: {m}"))
        .collect();
    rows.push(vec![
        cs(BASELINE, Style::new().add_modifier(Modifier::BOLD)),
        cs("-", dim),
        cs("-", dim),
        cs("-", dim),
        c(base
            .str("status.state")
            .unwrap_or_else(|| "reference".into())),
        cs("(the reference)", dim),
        c(""),
    ]);
    for name in names(root) {
        let p = match load(root, &name) {
            Ok(p) => p,
            Err(e) => {
                problems.push(e);
                rows.push(vec![
                    c(&name),
                    cs("does not load", red),
                    c(""),
                    c(""),
                    c(""),
                    c(""),
                    c(""),
                ]);
                continue;
            }
        };
        problems.extend(p.problems().into_iter().map(|m| format!("{name}: {m}")));
        let dev: Vec<String> = p.deviations().iter().map(|e| e.key.clone()).collect();
        let files: Vec<&str> = ["kernel-map.md", "doctor.md", "results"]
            .into_iter()
            .filter(|f| p.dir.join(f).exists())
            .collect();
        let state = p.str("status.state").unwrap_or_else(|| "?".into());
        rows.push(vec![
            cs(&name, Style::new().add_modifier(Modifier::BOLD)),
            c(p.str("gpu.name").unwrap_or_else(|| "?".into())),
            c(p.str("gpu.arch").unwrap_or_else(|| "?".into())),
            c(p.int("gpu.sms")
                .map(|n| n.to_string())
                .unwrap_or_else(|| "?".into())),
            cs(
                &state,
                if state == "verified" {
                    green
                } else {
                    Style::new()
                },
            ),
            if dev.is_empty() {
                cs("none", green)
            } else {
                cs(dev.join(", "), yellow)
            },
            c(files.join(" ")),
        ]);
    }
    let mut lines = vec![look.title(
        "GPU PROFILES",
        &format!("{}: each one extends the baseline", root.display()),
    )];
    lines.extend(look.grid(
        &rows,
        Some(&[
            "profile",
            "GPU",
            "arch",
            "SMs",
            "state",
            "differs from baseline",
            "files",
        ]),
        &[false, false, false, true, false, false, false],
    ));
    for m in &problems {
        lines.push(Line::from(Span::styled(format!("problem: {m}"), red)));
    }
    print!("{}", to_ansi(&lines, color));
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} problem(s) in {}",
            problems.len(),
            root.display()
        ))
    }
}

fn show(o: &Options, root: &Path, name: &str, as_toml: bool) -> Result<(), String> {
    let p = load(root, name)?;
    if as_toml {
        let mut doc = Doc::default();
        for e in &p.entries {
            doc.set(&e.key, e.value.clone());
        }
        print!(
            "# heidtrace profile {} ({})\n{}",
            p.name,
            p.chain.join(" -> "),
            doc.render()
        );
        return Ok(());
    }
    let (look, color) = look(o);
    let dim = Style::new().fg(Color::DarkGray);
    let own = Style::new().fg(Color::Cyan);
    let dev_style = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    // The GPU first, then the setup in baseline order, then the notes.
    let rank = |k: &str| match k.split('.').next() {
        Some("gpu") => 0,
        Some("status") => 1,
        Some("notes") => 3,
        _ => 2,
    };
    let mut shown: Vec<&Entry> = p.entries.iter().collect();
    shown.sort_by_key(|e| rank(&e.key));
    let rows: Vec<Vec<Cell>> = shown
        .into_iter()
        .map(|e| {
            let (from_txt, style) = if e.from == BASELINE {
                (e.from.clone(), dim)
            } else if descriptive(&e.key) {
                (e.from.clone(), own)
            } else {
                (format!("{} (differs)", e.from), dev_style)
            };
            vec![
                c(&e.key),
                cs(
                    e.value.to_string(),
                    if e.from == BASELINE {
                        Style::new()
                    } else {
                        style
                    },
                ),
                cs(from_txt, style),
            ]
        })
        .collect();
    let mut lines = vec![look.title(&format!("PROFILE {}", p.name), &p.chain.join(" -> "))];
    lines.extend(look.grid(
        &rows,
        Some(&["key", "value", "from"]),
        &[false, false, false],
    ));

    let dev = p.deviations();
    let mut notes: Vec<Line> = Vec::new();
    if p.name != BASELINE {
        notes.push(if dev.is_empty() {
            Line::from(Span::styled(
                "same setup as the baseline: results compare directly with every other GPU",
                Style::new().fg(Color::Green),
            ))
        } else {
            Line::from(Span::styled(
                format!(
                    "differs from the baseline in {}: say so when comparing results",
                    dev.iter()
                        .map(|e| e.key.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                Style::new().fg(Color::Yellow),
            ))
        });
    }
    for m in p.problems() {
        notes.push(Line::from(Span::styled(
            format!("problem: {m}"),
            Style::new().fg(Color::Red),
        )));
    }
    if let (Some(arch), Ok(nvml)) = (p.str("gpu.arch"), Nvml::load()) {
        if let Some(i) = nvml.visible().first() {
            if let Ok(d) = nvml.device(*i) {
                if let Some(here) = d.info.sm() {
                    if here != arch {
                        notes.push(Line::from(Span::styled(
                            format!(
                                "note: this machine has {here} ({}), the profile is for {arch}",
                                d.info.name
                            ),
                            dim,
                        )));
                    }
                }
            }
        }
    }
    lines.extend(notes);
    print!("{}", to_ansi(&lines, color));
    Ok(())
}

// ------------------------------------------------------------------- new --

/// The template with its `[gpu]` keys replaced by what NVML reported. Keys
/// NVML did not report keep the template's placeholder.
fn fill_template(template: &str, gpu: Option<&Doc>) -> String {
    let Some(gpu) = gpu else {
        return template.to_string();
    };
    let mut section = String::new();
    template
        .lines()
        .map(|line| {
            let t = line.trim();
            if t.starts_with('[') {
                section = t.to_string();
            } else if section == "[gpu]" {
                if let Some((key, _)) = t.split_once('=') {
                    if let Some(v) = gpu.get(key.trim()) {
                        return format!("{} = {v}", key.trim());
                    }
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn new(root: &Path, name: &str, collect: bool, python: &str) -> Result<(), String> {
    if !valid_name(name) {
        return Err(format!(
            "profile names use lowercase letters, digits, and '-' (for example h100-sxm), not {name:?}"
        ));
    }
    load(root, BASELINE)?;
    let dir = root.join(name);
    if dir.exists() {
        return Err(format!("{} exists already", dir.display()));
    }
    // Describe the GPU in this machine, when there is one.
    let mut gpu = Doc::default();
    let mut found = false;
    if let Ok(nvml) = Nvml::load() {
        if let Some(i) = nvml.visible().first() {
            if let Ok(d) = nvml.device(*i) {
                let info = &d.info;
                gpu.set("name", Val::Str(info.name.clone()));
                if let Some(sm) = info.sm() {
                    gpu.set("arch", Val::Str(sm));
                }
                if let Some(n) = info.sms() {
                    gpu.set("sms", Val::Int(n as i64));
                }
                gpu.set(
                    "memory_gib",
                    Val::Int((info.mem_total as f64 / (1u64 << 30) as f64).round() as i64),
                );
                if let Some(d) = nvml.driver() {
                    gpu.set("driver", Val::Str(d));
                }
                found = true;
            }
        }
    }
    let text = fill_template(TEMPLATE_GPU, found.then_some(&gpu));
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    fs::write(dir.join("gpu.toml"), text).map_err(|e| e.to_string())?;
    eprintln!("created {}", dir.join("gpu.toml").display());
    if collect {
        crate::doctor::run(crate::doctor::Options {
            python: python.to_string(),
            markdown: Some(dir.join("doctor.md")),
            unicode: false,
            color: Some(false),
        })?;
        crate::kernel_map::run(crate::kernel_map::Options {
            paths: Vec::new(),
            python: Some(python.to_string()),
            triton: None,
            no_triton: false,
            arch: None,
            kernels: true,
            grep: None,
            markdown: Some(dir.join("kernel-map.md")),
            unicode: false,
            color: Some(false),
        })?;
        let path = dir.join("gpu.toml");
        let t = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        fs::write(
            &path,
            t.replacen("state = \"new\"", "state = \"mapped\"", 1),
        )
        .map_err(|e| e.to_string())?;
    } else {
        eprintln!(
            "next: heidtrace profile new {name} --collect, or run doctor and kernel-map with --markdown into {}",
            dir.display()
        );
    }
    Ok(())
}

// --------------------------------------------------------------- kernels --

/// Print the device probe kernels of a profile, check them against its
/// kernel-map.md, and with `write` put them in probes/gpu-kernels/kernels.def.
fn kernels(o: &Options, root: &Path, name: &str, write: bool) -> Result<(), String> {
    let p = load(root, name)?;
    let ks = p.kernels()?;
    if ks.is_empty() {
        return Err(format!("profile {name} has no device_probes.kernels"));
    }
    let map = fs::read_to_string(p.dir.join("kernel-map.md")).ok();
    let (look, color) = look(o);
    let rows: Vec<Vec<Cell>> = ks
        .iter()
        .map(|k| {
            let from = p
                .entries
                .iter()
                .find(|e| e.key == "device_probes.kernels")
                .map(|e| e.from.clone())
                .unwrap_or_default();
            let mapped = match &map {
                None => cs("no kernel-map.md", Style::new().fg(Color::DarkGray)),
                Some(m) if m.contains(&format!("`{}`", k.name)) => {
                    cs("has PTX", Style::new().fg(Color::Green))
                }
                Some(_) => cs("not in the map", Style::new().fg(Color::Yellow)),
            };
            vec![c(&k.point), c(&k.short), c(&k.name), mapped, c(from)]
        })
        .collect();
    let mut lines = vec![Line::from(Span::styled(
        format!("device probe kernels of {name}"),
        Style::new().add_modifier(Modifier::BOLD),
    ))];
    lines.extend(look.grid(
        &rows,
        Some(&["point", "short", "kernel", "kernel-map", "from"]),
        &[false; 5],
    ));
    print!("{}", to_ansi(&lines, color));
    if write {
        let repo = root.parent().unwrap_or(Path::new("."));
        let path = repo.join(KERNELS_DEF);
        fs::write(&path, kernels_def(name, &ks)).map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!(
            "wrote {}; rebuild with make -C probes/gpu-kernels",
            path.display()
        );
    }
    Ok(())
}

pub fn run(o: Options) -> Result<(), String> {
    let root = root(o.gpus.as_deref())?;
    match &o.action {
        Action::List => list(&o, &root),
        Action::Show { name, toml } => show(&o, &root, name, *toml),
        Action::New {
            name,
            collect,
            python,
        } => new(&root, name, *collect, python),
        Action::Kernels { name, write } => kernels(&o, &root, name, *write),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("heidtrace-profiles-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("t4")).unwrap();
        fs::create_dir_all(dir.join("h100")).unwrap();
        fs::create_dir_all(dir.join("h100-tuned")).unwrap();
        fs::create_dir_all(dir.join("loop")).unwrap();
        fs::write(
            dir.join("baseline.toml"),
            "[status]\nstate = \"reference\"\n\
             [server]\nmodel = \"small\"\nattention_backend = \"TRITON_ATTN\"\n[workload]\nburst = 8\n",
        )
        .unwrap();
        fs::write(
            dir.join("t4/gpu.toml"),
            "extends = \"baseline\"\n[gpu]\nname = \"Tesla T4\"\narch = \"sm_75\"\n\
             [status]\nstate = \"verified\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("h100/gpu.toml"),
            "extends = \"baseline\"\n[gpu]\narch = \"sm_90\"\n[server]\nmodel = \"big\"\nmodle = \"typo\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("h100-tuned/gpu.toml"),
            "extends = \"h100\"\n[workload]\nburst = 64\n",
        )
        .unwrap();
        fs::write(dir.join("loop/gpu.toml"), "extends = \"loop\"\n").unwrap();
        fs::create_dir_all(dir.join("_old")).unwrap();
        fs::write(dir.join("_old/gpu.toml"), TEMPLATE_GPU).unwrap();
        dir
    }

    #[test]
    fn merges_over_the_baseline() {
        let root = tree();
        let t4 = load(&root, "t4").unwrap();
        assert_eq!(t4.chain, ["t4", "baseline"]);
        assert_eq!(t4.str("server.model").as_deref(), Some("small"));
        assert!(t4.deviations().is_empty());
        assert!(t4.problems().is_empty());

        let h = load(&root, "h100").unwrap();
        assert_eq!(h.str("server.model").as_deref(), Some("big"));
        let dev: Vec<&str> = h.deviations().iter().map(|e| e.key.as_str()).collect();
        assert_eq!(dev, ["server.model", "server.modle"]);
        assert_eq!(h.unknown, ["server.modle"]);
        let problems = h.problems().join("\n");
        assert!(problems.contains("server.modle is not a baseline key"));
        assert!(problems.contains("gpu.name is missing"));
        assert!(problems.contains("status.state is missing"));

        let tuned = load(&root, "h100-tuned").unwrap();
        assert_eq!(tuned.chain, ["h100-tuned", "h100", "baseline"]);
        assert_eq!(tuned.int("workload.burst"), Some(64));
        assert_eq!(tuned.str("server.model").as_deref(), Some("big"));

        assert!(load(&root, "loop").unwrap_err().contains("loops"));
        assert!(load(&root, "nope").is_err());
        assert_eq!(names(&root), ["h100", "h100-tuned", "loop", "t4"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn applies_to_a_session() {
        let root = std::env::temp_dir().join(format!("heidtrace-apply-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("h100")).unwrap();
        fs::write(
            root.join("baseline.toml"),
            "[server]\nmodel = \"small\"\nattention_backend = \"TRITON_ATTN\"\nvllm_args = []\n\
             [workload]\nburst = 8\nmax_tokens = 32\n",
        )
        .unwrap();
        fs::write(
            root.join("h100/gpu.toml"),
            "[server]\nmodel = \"big\"\ndtype = \"bfloat16\"\nvllm_args = [\"--max-num-seqs\", \"64\"]\n\
             [workload]\nburst = 64\n",
        )
        .unwrap();
        let mut o = crate::session::Options::default();
        apply(&load(&root, "h100").unwrap(), &mut o).unwrap();
        assert_eq!(o.model, "big");
        assert_eq!(o.server.dtype, "bfloat16");
        assert_eq!(o.server.attention_backend.as_deref(), Some("TRITON_ATTN"));
        assert_eq!(o.vllm_args, ["--max-num-seqs", "64"]);
        assert_eq!((o.burst, o.max_tokens), (64, 32));
        assert_eq!(o.profile.as_deref(), Some("h100"));

        fs::write(root.join("h100/gpu.toml"), "[workload]\nburst = \"many\"\n").unwrap();
        let mut o = crate::session::Options::default();
        assert!(apply(&load(&root, "h100").unwrap(), &mut o)
            .unwrap_err()
            .contains("workload.burst"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn template_is_a_valid_profile() {
        // The template parses and extends the baseline. tree() holds an _old
        // folder, which names() must skip (checked in
        // merges_over_the_baseline, which owns that directory).
        let doc = crate::toml::parse(TEMPLATE_GPU).unwrap();
        assert_eq!(doc.get("extends"), Some(&Val::Str("baseline".into())));
        assert_eq!(doc.get("status.state"), Some(&Val::Str("new".into())));

        // NVML values replace the placeholders; keys it did not report stay.
        let mut gpu = Doc::default();
        gpu.set("name", Val::Str("NVIDIA H100 80GB HBM3".into()));
        gpu.set("arch", Val::Str("sm_90".into()));
        let filled = fill_template(TEMPLATE_GPU, Some(&gpu));
        let doc = crate::toml::parse(&filled).unwrap();
        assert_eq!(
            doc.get("gpu.name"),
            Some(&Val::Str("NVIDIA H100 80GB HBM3".into()))
        );
        assert_eq!(doc.get("gpu.arch"), Some(&Val::Str("sm_90".into())));
        assert_eq!(doc.get("gpu.sms"), Some(&Val::Int(0)));
        assert_eq!(fill_template(TEMPLATE_GPU, None), TEMPLATE_GPU);
    }

    #[test]
    fn device_probe_kernels() {
        let k = parse_kernel("G1 attn2d kernel_unified_attention_2d").unwrap();
        assert_eq!((k.point.as_str(), k.short.as_str()), ("G1", "attn2d"));
        assert!(parse_kernel("attn2d kernel_unified_attention_2d").is_err());
        assert!(parse_kernel("X1 attn2d k").is_err());
        assert!(parse_kernel("G1 2d k").is_err());
        assert!(parse_kernel("G1 a k\"x").is_err());
        let def = kernels_def("t4", &[k]);
        assert!(def.contains("K(attn2d, G1, \"kernel_unified_attention_2d\")\n"));

        let root = std::env::temp_dir().join(format!("heidtrace-kernels-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("a100")).unwrap();
        fs::write(
            root.join("baseline.toml"),
            "[device_probes]\nkernels = [\"G1 attn2d kernel_unified_attention_2d\", \"G2 cache reshape_and_cache_kernel_flash\"]\n",
        )
        .unwrap();
        fs::write(
            root.join("a100/gpu.toml"),
            "[gpu]\nname = \"A100\"\narch = \"sm_80\"\n[status]\nstate = \"new\"\n\
             [device_probes]\nkernels = [\"G1 a k1\", \"G1 a k2\"]\n",
        )
        .unwrap();
        assert_eq!(load(&root, BASELINE).unwrap().kernels().unwrap().len(), 2);
        let a = load(&root, "a100").unwrap();
        assert!(a.problems().join("\n").contains("names a twice"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn profile_names() {
        assert!(valid_name("h100-sxm"));
        assert!(!valid_name("baseline"));
        assert!(!valid_name("H100"));
        assert!(!valid_name("../x"));
    }
}
