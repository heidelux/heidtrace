//! `heidtrace gpu`: live device counters from NVML, and a recorder that writes
//! them on the trace clock.
//!
//! The view needs nothing but an NVIDIA driver: no bpftime, no probes, no
//! root. It is the first thing to run on a new GPU, and `--once` prints a
//! snapshot to paste into an issue. `--csv` writes one row per GPU per
//! sample with a `CLOCK_MONOTONIC` time, the clock every probe uses, so
//! `heidtrace top` can show the device next to the engine steps, live and in
//! replay. `scripts/run.sh` starts the recorder next to every probe.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self as term, Event as TermEvent, KeyCode, KeyEventKind};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

pub use crate::nvml::Sample;
use crate::nvml::{proc_name, throttle_names, Info, Nvml};
use crate::session::sys;
use crate::view::{c, cs, plain_size, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

pub struct Options {
    pub interval: f64,
    pub once: bool,
    pub csv: Option<PathBuf>,
    pub quiet: bool,
    pub gpus: Vec<u32>,
    pub pcie: bool,
    pub plain: bool,
    pub unicode: bool,
    pub color: Option<bool>,
}

const HISTORY: usize = 120;

pub const CSV_HEADER: &str = "ts_ns,gpu,util_gpu,util_mem,mem_used_mib,mem_total_mib,\
sm_mhz,mem_mhz,power_w,temp_c,pcie_rx_mbs,pcie_tx_mbs,pstate,throttle";

fn opt<T: ToString>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

pub fn csv_row(gpu: u32, s: &Sample) -> String {
    format!(
        "{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        s.ts,
        gpu,
        opt(s.util_gpu),
        opt(s.util_mem),
        s.mem_used >> 20,
        s.mem_total >> 20,
        opt(s.sm_mhz),
        opt(s.mem_mhz),
        opt(s.power_mw.map(|p| format!("{:.1}", p as f64 / 1000.0))),
        opt(s.temp_c),
        opt(s.pcie_rx_kbs.map(|k| format!("{:.1}", k as f64 / 1000.0))),
        opt(s.pcie_tx_kbs.map(|k| format!("{:.1}", k as f64 / 1000.0))),
        opt(s.pstate),
        opt(s.throttle.map(|t| format!("{t:#x}"))),
    )
}

/// Parse one row written by `csv_row`. Returns the GPU index and the sample.
pub fn parse_csv_row(line: &str) -> Option<(u32, Sample)> {
    let f: Vec<&str> = line.trim_end().split(',').collect();
    if f.len() < 14 || f[0] == "ts_ns" {
        return None;
    }
    let num = |s: &str| s.parse::<f64>().ok();
    let u = |s: &str| s.parse::<u32>().ok();
    Some((
        f[1].parse().ok()?,
        Sample {
            ts: f[0].parse().ok()?,
            util_gpu: u(f[2]),
            util_mem: u(f[3]),
            mem_used: f[4].parse::<u64>().ok()? << 20,
            mem_total: f[5].parse::<u64>().ok()? << 20,
            sm_mhz: u(f[6]),
            mem_mhz: u(f[7]),
            power_mw: num(f[8]).map(|w| (w * 1000.0) as u32),
            temp_c: u(f[9]),
            pcie_rx_kbs: num(f[10]).map(|m| (m * 1000.0) as u32),
            pcie_tx_kbs: num(f[11]).map(|m| (m * 1000.0) as u32),
            pstate: f[12].parse().ok(),
            throttle: u64::from_str_radix(f[13].trim_start_matches("0x"), 16).ok(),
        },
    ))
}

// ---------------------------------------------------------------- render --

pub fn gib(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// A bar of `width` characters filled to `frac`.
pub fn bar(frac: f64, width: usize, unicode: bool) -> String {
    let frac = frac.clamp(0.0, 1.0);
    let n = (frac * width as f64).round() as usize;
    let (on, off) = if unicode { ("█", "░") } else { ("#", ".") };
    format!("{}{}", on.repeat(n), off.repeat(width - n))
}

/// A sparkline of percentages (0 to 100), newest last.
pub fn spark(values: impl Iterator<Item = Option<u32>>, unicode: bool) -> String {
    const ASCII: [char; 9] = [' ', '.', ':', '-', '=', '+', '*', '#', '@'];
    const UNICODE: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let ramp = if unicode { UNICODE } else { ASCII };
    values
        .map(|v| match v {
            None => '?',
            Some(0) => ramp[0],
            Some(p) => ramp[(1 + (p.min(100) as usize * 7) / 100).min(8)],
        })
        .collect()
}

pub fn level_style(pct: f64) -> Style {
    if pct >= 90.0 {
        Style::new().fg(Color::Red).add_modifier(Modifier::BOLD)
    } else if pct >= 70.0 {
        Style::new().fg(Color::Yellow)
    } else {
        Style::new().fg(Color::Green)
    }
}

pub struct Gpu {
    pub info: Info,
    pub history: VecDeque<Sample>,
    pub procs: Option<Vec<(u32, String, Option<u64>)>>,
}

pub struct Header<'a> {
    pub driver: &'a str,
    pub cuda: &'a str,
    pub status: &'a str,
    pub width: usize,
    pub help: bool,
}

pub fn render(gpus: &[Gpu], h: &Header, look: &Look, unicode: bool) -> Vec<Line<'static>> {
    let bold = Style::new().add_modifier(Modifier::BOLD);
    let dim = Style::new().fg(Color::DarkGray);
    let yellow = Style::new().fg(Color::Yellow);
    let head = format!(
        " heidtrace gpu | driver {} | CUDA {} | {} GPU{} | {} ",
        h.driver,
        h.cuda,
        gpus.len(),
        if gpus.len() == 1 { "" } else { "s" },
        h.status
    );
    let width = h.width.max(1);
    let head: String = format!("{head:<width$}").chars().take(width).collect();
    let mut lines = vec![
        Line::from(Span::styled(
            head,
            Style::new()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        Line::raw(""),
    ];

    // ---- what each GPU is
    let rows: Vec<Vec<Cell>> = gpus
        .iter()
        .map(|g| {
            let i = &g.info;
            vec![
                c(i.index),
                cs(&i.name, bold),
                c(i.sm().unwrap_or_else(|| "-".into())),
                c(format!("{} GiB", gib(i.mem_total))),
                c(i.bus_width
                    .map(|b| format!("{b}-bit"))
                    .unwrap_or_else(|| "-".into())),
                c(i.max_sm_mhz
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "-".into())),
                c(i.power_limit_mw
                    .map(|p| format!("{} W", p / 1000))
                    .unwrap_or_else(|| "-".into())),
                c(i.pcie
                    .map(|(g, w)| format!("gen{g} x{w}"))
                    .unwrap_or_else(|| "-".into())),
            ]
        })
        .collect();
    lines.push(look.title("DEVICES", "static, from NVML"));
    lines.extend(look.grid(
        &rows,
        Some(&[
            "gpu",
            "name",
            "arch",
            "memory",
            "bus",
            "SM max MHz",
            "power cap",
            "PCIe link",
        ]),
        &[true, false, false, true, true, true, true, false],
    ));
    lines.push(Line::raw(""));

    // ---- live counters
    let rows: Vec<Vec<Cell>> = gpus
        .iter()
        .map(|g| {
            let Some(s) = g.history.back() else {
                return vec![c(g.info.index), c("waiting for the first sample")];
            };
            let mem_frac = if s.mem_total > 0 {
                s.mem_used as f64 / s.mem_total as f64
            } else {
                0.0
            };
            let util = s.util_gpu.map(|u| u as f64).unwrap_or(0.0);
            let power = match (s.power_mw, g.info.power_limit_mw) {
                (Some(p), Some(l)) => format!("{:.0}/{} W", p as f64 / 1000.0, l / 1000),
                (Some(p), None) => format!("{:.0} W", p as f64 / 1000.0),
                _ => "-".into(),
            };
            let sm = match (s.sm_mhz, g.info.max_sm_mhz) {
                (Some(m), Some(x)) if x > 0 => format!("{m} ({:.0}%)", 100.0 * m as f64 / x as f64),
                (Some(m), _) => m.to_string(),
                _ => "-".into(),
            };
            let held: Vec<&str> = s
                .throttle
                .map(throttle_names)
                .unwrap_or_default()
                .into_iter()
                .filter(|n| *n != "idle" || s.util_gpu.unwrap_or(0) == 0)
                .collect();
            let mbs = |k: Option<u32>| {
                k.map(|k| format!("{:.0}", k as f64 / 1000.0))
                    .unwrap_or_else(|| "-".into())
            };
            vec![
                c(g.info.index),
                cs(
                    s.util_gpu
                        .map(|u| format!("{u}%"))
                        .unwrap_or_else(|| "-".into()),
                    level_style(util),
                ),
                c(s.util_mem
                    .map(|u| format!("{u}%"))
                    .unwrap_or_else(|| "-".into())),
                cs(
                    format!(
                        "{} {}/{} GiB",
                        bar(mem_frac, 10, unicode),
                        gib(s.mem_used),
                        gib(s.mem_total)
                    ),
                    level_style(100.0 * mem_frac),
                ),
                c(sm),
                c(power),
                c(s.temp_c
                    .map(|t| format!("{t} C"))
                    .unwrap_or_else(|| "-".into())),
                c(mbs(s.pcie_rx_kbs)),
                c(mbs(s.pcie_tx_kbs)),
                c(s.pstate
                    .map(|p| format!("P{p}"))
                    .unwrap_or_else(|| "-".into())),
                if held.is_empty() {
                    c("-")
                } else {
                    cs(held.join(", "), yellow)
                },
            ]
        })
        .collect();
    lines.push(look.title(
        "LIVE",
        "util = share of time a kernel ran, not how busy the SMs were; rx, tx = PCIe",
    ));
    lines.extend(look.grid(
        &rows,
        Some(&[
            "gpu",
            "util",
            "mem util",
            "memory used",
            "SM MHz",
            "power",
            "temp",
            "rx MB/s",
            "tx MB/s",
            "P",
            "held by",
        ]),
        &[
            true, true, true, false, true, true, true, true, true, false, false,
        ],
    ));
    lines.push(Line::raw(""));

    // ---- history
    let span = width.saturating_sub(16).clamp(10, HISTORY);
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    for g in gpus {
        let tail: Vec<&Sample> = g.history.iter().rev().take(span).rev().collect();
        let pad = " ".repeat(span - tail.len());
        rows.push(vec![
            c(g.info.index),
            c("util"),
            cs(
                format!("{pad}{}", spark(tail.iter().map(|s| s.util_gpu), unicode)),
                Style::new().fg(Color::Green),
            ),
        ]);
        rows.push(vec![
            c(""),
            c("memory"),
            cs(
                format!(
                    "{pad}{}",
                    spark(
                        tail.iter()
                            .map(|s| (s.mem_total > 0)
                                .then(|| (100 * s.mem_used / s.mem_total) as u32)),
                        unicode
                    )
                ),
                Style::new().fg(Color::Blue),
            ),
        ]);
    }
    lines.push(look.title("HISTORY", "newest on the right"));
    lines.extend(look.grid(&rows, None, &[true, false, false]));
    lines.push(Line::raw(""));

    // ---- processes
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let mut unknown = false;
    for g in gpus {
        match &g.procs {
            Some(ps) => {
                for (pid, name, mem) in ps {
                    rows.push(vec![
                        c(g.info.index),
                        c(pid),
                        c(name),
                        c(mem
                            .map(|m| format!("{} GiB", gib(m)))
                            .unwrap_or_else(|| "-".into())),
                    ]);
                }
            }
            None => unknown = true,
        }
    }
    let detail = if unknown {
        "the driver does not list processes for some GPUs"
    } else {
        "processes with a CUDA context"
    };
    lines.push(look.title("PROCESSES", detail));
    if rows.is_empty() {
        lines.push(Line::from(Span::styled("  none", dim)));
    } else {
        lines.extend(look.grid(
            &rows,
            Some(&["gpu", "pid", "name", "GPU memory"]),
            &[true, true, false, true],
        ));
    }
    if h.help {
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled("q quit", dim)));
    }
    lines
}

// ------------------------------------------------------------------ main --

pub fn run(o: Options) -> Result<(), String> {
    let nvml = Nvml::load()?;
    let indices = if o.gpus.is_empty() {
        nvml.visible()
    } else {
        o.gpus.clone()
    };
    if indices.is_empty() {
        return Err("no GPU visible (check CUDA_VISIBLE_DEVICES)".into());
    }
    let devices = indices
        .iter()
        .map(|&i| nvml.device(i))
        .collect::<Result<Vec<_>, _>>()?;
    let driver = nvml.driver().unwrap_or_else(|| "?".into());
    let cuda = nvml.cuda().unwrap_or_else(|| "?".into());
    let mut gpus: Vec<Gpu> = devices
        .iter()
        .map(|d| Gpu {
            info: d.info.clone(),
            history: VecDeque::new(),
            procs: None,
        })
        .collect();

    let mut csv = match &o.csv {
        Some(p) => {
            let mut w =
                BufWriter::new(File::create(p).map_err(|e| format!("{}: {e}", p.display()))?);
            writeln!(w, "{CSV_HEADER}").map_err(|e| e.to_string())?;
            Some(w)
        }
        None => None,
    };
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let tty = io::stdout().is_terminal() && !o.plain && !o.once && !o.quiet;
    let color = o.color.unwrap_or(io::stdout().is_terminal());
    let interval = Duration::from_secs_f64(o.interval.max(0.05));
    let mut names: HashMap<u32, String> = HashMap::new();
    sys::catch_signals();

    let mut terminal = if tty { Some(ratatui::init()) } else { None };
    let result = (|| -> Result<(), String> {
        let mut next = Instant::now();
        loop {
            for (g, d) in gpus.iter_mut().zip(&devices) {
                let s = d.sample(o.pcie);
                if let Some(w) = csv.as_mut() {
                    writeln!(w, "{}", csv_row(g.info.index, &s)).map_err(|e| e.to_string())?;
                }
                g.history.push_back(s);
                while g.history.len() > HISTORY {
                    g.history.pop_front();
                }
                if !o.quiet {
                    g.procs = d.processes().map(|ps| {
                        ps.into_iter()
                            .map(|p| {
                                let name = names
                                    .entry(p.pid)
                                    .or_insert_with(|| proc_name(p.pid))
                                    .clone();
                                (p.pid, name, p.mem)
                            })
                            .collect()
                    });
                }
            }
            if let Some(w) = csv.as_mut() {
                w.flush().map_err(|e| e.to_string())?;
            }
            let status = format!("every {:.1} s", interval.as_secs_f64());
            if let Some(t) = terminal.as_mut() {
                t.draw(|frame| {
                    let area = frame.area();
                    let h = Header {
                        driver: &driver,
                        cuda: &cuda,
                        status: &status,
                        width: area.width as usize,
                        help: true,
                    };
                    frame.render_widget(Paragraph::new(render(&gpus, &h, &look, o.unicode)), area);
                })
                .map_err(|e| e.to_string())?;
            } else if !o.quiet {
                let (w, _) = plain_size();
                let h = Header {
                    driver: &driver,
                    cuda: &cuda,
                    status: if o.once { "snapshot" } else { &status },
                    width: w as usize,
                    help: false,
                };
                let mut text = to_ansi(&render(&gpus, &h, &look, o.unicode), color);
                if !o.once {
                    text.push_str(&"-".repeat(40));
                    text.push('\n');
                }
                let mut out = io::stdout();
                if out
                    .write_all(text.as_bytes())
                    .and_then(|_| out.flush())
                    .is_err()
                {
                    return Ok(());
                }
            }
            if o.once {
                return Ok(());
            }
            next += interval;
            // Wait for the next tick, watching keys and stop signals.
            loop {
                if sys::stopped() {
                    return Ok(());
                }
                let left = next.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                let slice = left.min(Duration::from_millis(50));
                if tty {
                    if term::poll(slice).map_err(|e| e.to_string())? {
                        if let TermEvent::Key(k) = term::read().map_err(|e| e.to_string())? {
                            if k.kind == KeyEventKind::Press
                                && matches!(k.code, KeyCode::Char('q') | KeyCode::Esc)
                            {
                                return Ok(());
                            }
                        }
                    }
                } else {
                    std::thread::sleep(slice);
                }
            }
            if Instant::now() > next + interval {
                next = Instant::now(); // fell behind, do not burst
            }
        }
    })();
    if terminal.is_some() {
        ratatui::restore();
    }
    if let Some(w) = csv.as_mut() {
        let _ = w.flush();
    }
    result
}

// ------------------------------------------------- gpu.csv next to a trace --

/// Follows a `gpu.csv` written by `heidtrace gpu --csv` and answers "what
/// did the device look like at trace time t". Used by `heidtrace top`, live
/// and in replay, because both files carry `CLOCK_MONOTONIC` times.
pub struct GpuCsv {
    path: PathBuf,
    reader: Option<std::io::BufReader<File>>,
    carry: String,
    gpu: Option<u32>,
    samples: VecDeque<Sample>,
}

impl GpuCsv {
    /// `None` when there is no such file and nothing will write it (no
    /// recorder runs without a probe, so a missing file stays missing).
    pub fn open(path: &std::path::Path) -> Option<GpuCsv> {
        path.exists().then(|| GpuCsv {
            path: path.to_path_buf(),
            reader: None,
            carry: String::new(),
            gpu: None,
            samples: VecDeque::new(),
        })
    }

    fn pull(&mut self) {
        use std::io::BufRead;
        if self.reader.is_none() {
            self.reader = File::open(&self.path).ok().map(std::io::BufReader::new);
        }
        let Some(r) = self.reader.as_mut() else {
            return;
        };
        let mut line = String::new();
        loop {
            line.clear();
            match r.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            self.carry.push_str(&line);
            if !self.carry.ends_with('\n') {
                continue;
            }
            let text = std::mem::take(&mut self.carry);
            if let Some((gpu, s)) = parse_csv_row(&text) {
                if *self.gpu.get_or_insert(gpu) == gpu {
                    self.samples.push_back(s);
                }
            }
            if self.samples.len() > 100_000 {
                break; // read the rest on the next call
            }
        }
    }

    /// The latest sample taken at or before `ts`.
    pub fn at(&mut self, ts: u64) -> Option<Sample> {
        self.pull();
        while self.samples.len() > 1 && self.samples[1].ts <= ts {
            self.samples.pop_front();
        }
        self.samples.front().filter(|s| s.ts <= ts).cloned()
    }
}

/// One line with the device state, for the top of the trace views.
pub fn strip(s: &Sample, unicode: bool) -> Line<'static> {
    let dim = Style::new().fg(Color::DarkGray);
    let mem_frac = if s.mem_total > 0 {
        s.mem_used as f64 / s.mem_total as f64
    } else {
        0.0
    };
    let util = s.util_gpu.unwrap_or(0) as f64;
    let held: Vec<&str> = s
        .throttle
        .map(throttle_names)
        .unwrap_or_default()
        .into_iter()
        .filter(|n| *n != "idle")
        .collect();
    let mut spans = vec![
        Span::styled(" GPU ", dim),
        Span::styled(
            s.util_gpu
                .map(|u| format!("{u:>3}%"))
                .unwrap_or_else(|| "  -".into()),
            level_style(util),
        ),
        Span::raw(" "),
        Span::styled(bar(util / 100.0, 10, unicode), level_style(util)),
        Span::styled("  mem ", dim),
        Span::styled(
            format!("{}/{} GiB", gib(s.mem_used), gib(s.mem_total)),
            level_style(100.0 * mem_frac),
        ),
        Span::styled("  SM ", dim),
        Span::raw(
            s.sm_mhz
                .map(|m| format!("{m} MHz"))
                .unwrap_or_else(|| "-".into()),
        ),
        Span::styled("  power ", dim),
        Span::raw(
            s.power_mw
                .map(|p| format!("{:.0} W", p as f64 / 1000.0))
                .unwrap_or_else(|| "-".into()),
        ),
        Span::styled("  temp ", dim),
        Span::raw(
            s.temp_c
                .map(|t| format!("{t} C"))
                .unwrap_or_else(|| "-".into()),
        ),
        Span::styled("  PCIe rx/tx ", dim),
        Span::raw(format!(
            "{}/{} MB/s",
            s.pcie_rx_kbs
                .map(|k| (k / 1000).to_string())
                .unwrap_or_else(|| "-".into()),
            s.pcie_tx_kbs
                .map(|k| (k / 1000).to_string())
                .unwrap_or_else(|| "-".into())
        )),
    ];
    if !held.is_empty() {
        spans.push(Span::styled(
            format!("  held: {}", held.join(", ")),
            Style::new().fg(Color::Yellow),
        ));
    }
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_round_trip() {
        let s = Sample {
            ts: 123,
            util_gpu: Some(87),
            util_mem: None,
            mem_used: 13 << 30,
            mem_total: 15 << 30,
            sm_mhz: Some(1590),
            mem_mhz: Some(5000),
            power_mw: Some(62_500),
            temp_c: Some(71),
            pcie_rx_kbs: Some(12_000),
            pcie_tx_kbs: None,
            pstate: Some(0),
            throttle: Some(0x4),
        };
        let row = csv_row(1, &s);
        assert_eq!(row.split(',').count(), CSV_HEADER.split(',').count());
        let (gpu, back) = parse_csv_row(&row).unwrap();
        assert_eq!(gpu, 1);
        assert_eq!(back.ts, 123);
        assert_eq!(back.util_gpu, Some(87));
        assert_eq!(back.util_mem, None);
        assert_eq!(back.mem_used, 13 << 30);
        assert_eq!(back.power_mw, Some(62_500));
        assert_eq!(back.pcie_rx_kbs, Some(12_000));
        assert_eq!(back.throttle, Some(0x4));
        assert!(parse_csv_row(CSV_HEADER).is_none());
    }

    #[test]
    fn sparkline_and_bar() {
        assert_eq!(spark([Some(0), Some(100), None].into_iter(), false), " @?");
        assert_eq!(bar(0.5, 4, false), "##..");
        assert_eq!(bar(2.0, 3, false), "###");
    }
}
