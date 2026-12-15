//! The device probe view: what happened inside the GPU kernels.
//!
//! `heidtrace top` switches to this view when the file it follows was written
//! by the gpu-kernels probe (it starts with `gk-format`). The probe prints
//! cumulative counters once per interval; this module turns them into rates
//! over a window, or totals since the probe started, per kernel:
//!
//! - launches, grid size, and threads per block;
//! - kernel duration (block 0 entry to the last block exit) and block
//!   duration, as averages and percentiles of log2 histograms;
//! - block time: the sum of block durations, and each kernel's share of it;
//! - how the blocks spread over the SMs;
//! - the offset between the GPU %globaltimer and the host clock.
//!
//! Keys: `/` search, `s` sort, up and down select, `t` window or total,
//! `p` pause, `+` and `-` replay speed, `q` quit.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self as term, Event as TermEvent, KeyCode, KeyEventKind};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::gpu::{self, GpuCsv};
use crate::view::{c, cs, plain_size, thousands, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

// ------------------------------------------------------------------ input --

/// Point and full name of the kernels in format 2 traces, which do not carry
/// `gk-kernel` lines.
fn describe_v2(kernel: &str) -> Info {
    let (point, name) = match kernel {
        "attn2d" => ("G1", "kernel_unified_attention_2d"),
        "attn3d" => ("G1", "kernel_unified_attention_3d"),
        "reduce" => ("G1", "reduce_segments"),
        "cache" => ("G2", "reshape_and_cache_kernel_flash"),
        _ => ("G?", "unknown kernel"),
    };
    Info {
        point: point.into(),
        name: name.into(),
    }
}

/// What a probed kernel is: its observation point and full kernel name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Info {
    pub point: String,
    pub name: String,
}

/// One `gk` line: cumulative counters of one kernel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    pub mono: u64,
    pub real: u64,
    pub kernel: String,
    pub launches: u64,
    pub blocks: u64,
    pub busy_ns: u64,
    pub skipped: u64,
    pub launch_gt: u64,
    pub end_gt: u64,
    pub spans: u64,
    pub span_ns: u64,
    pub grid: u64,
    pub threads: u64,
    pub hist: BTreeMap<u32, u64>,
    pub khist: BTreeMap<u32, u64>,
    pub sm: BTreeMap<u32, u64>,
}

fn pairs(v: &str) -> BTreeMap<u32, u64> {
    if v == "-" {
        return BTreeMap::new();
    }
    v.split(',')
        .filter_map(|p| {
            let (a, b) = p.split_once(':')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect()
}

fn fields(rest: &str) -> impl Iterator<Item = (&str, &str)> {
    rest.split(' ').filter_map(|f| f.split_once('='))
}

pub fn parse(line: &str) -> Option<Reading> {
    let rest = line.trim_end().strip_prefix("gk ")?;
    let mut r = Reading::default();
    for (k, v) in fields(rest) {
        let n = || v.parse::<u64>().unwrap_or(0);
        match k {
            "mono" => r.mono = n(),
            "real" => r.real = n(),
            "k" => r.kernel = v.to_string(),
            "launches" => r.launches = n(),
            "blocks" => r.blocks = n(),
            "busy_ns" => r.busy_ns = n(),
            "skipped" => r.skipped = n(),
            "launch_gt" => r.launch_gt = n(),
            "end_gt" => r.end_gt = n(),
            "spans" => r.spans = n(),
            "span_ns" => r.span_ns = n(),
            "grid" => r.grid = n(),
            "threads" => r.threads = n(),
            "hist" => r.hist = pairs(v),
            "khist" => r.khist = pairs(v),
            "sm" => r.sm = pairs(v),
            _ => {}
        }
    }
    (!r.kernel.is_empty()).then_some(r)
}

/// A `gk-kernel k=<short> point=<G1> name=<kernel>` line.
pub fn parse_kernel(line: &str) -> Option<(String, Info)> {
    let rest = line.trim_end().strip_prefix("gk-kernel ")?;
    let (mut k, mut info) = (String::new(), Info::default());
    for (key, v) in fields(rest) {
        match key {
            "k" => k = v.to_string(),
            "point" => info.point = v.to_string(),
            "name" => info.name = v.to_string(),
            _ => {}
        }
    }
    (!k.is_empty()).then_some((k, info))
}

/// The difference of two cumulative maps.
fn diff(new: &BTreeMap<u32, u64>, old: &BTreeMap<u32, u64>) -> BTreeMap<u32, u64> {
    new.iter()
        .map(|(k, v)| (*k, v.saturating_sub(*old.get(k).unwrap_or(&0))))
        .filter(|(_, v)| *v > 0)
        .collect()
}

/// Percentile of a log2 histogram (bucket b holds values in [2^b, 2^(b+1))),
/// interpolated inside the bucket. In nanoseconds.
pub fn hist_pct(h: &BTreeMap<u32, u64>, p: f64) -> Option<f64> {
    let total: u64 = h.values().sum();
    if total == 0 {
        return None;
    }
    let target = total as f64 * p / 100.0;
    let mut seen = 0.0;
    for (b, n) in h {
        let next = seen + *n as f64;
        if next >= target {
            let lo = (1u64 << b) as f64;
            let frac = if *n > 0 {
                (target - seen) / *n as f64
            } else {
                0.0
            };
            return Some(lo + lo * frac.clamp(0.0, 1.0));
        }
        seen = next;
    }
    h.keys().next_back().map(|b| (2u64 << b) as f64)
}

// ------------------------------------------------------------------ state --

/// One kernel over the window, or since the probe started.
#[derive(Clone, Default)]
pub struct Rates {
    pub kernel: String,
    pub info: Info,
    pub secs: f64,
    pub launches: u64,
    pub blocks: u64,
    pub busy_ns: u64,
    pub skipped: u64,
    pub spans: u64,
    pub span_ns: u64,
    pub grid: u64,
    pub threads: u64,
    pub hist: BTreeMap<u32, u64>,
    pub khist: BTreeMap<u32, u64>,
    pub sm: BTreeMap<u32, u64>,
    /// GPU %globaltimer minus host CLOCK_REALTIME, from the latest read.
    pub clock_skew_ns: Option<i64>,
}

impl Rates {
    pub fn per_s(&self, v: u64) -> f64 {
        if self.secs > 0.0 {
            v as f64 / self.secs
        } else {
            0.0
        }
    }
    pub fn kernel_avg(&self) -> Option<f64> {
        (self.spans > 0).then(|| self.span_ns as f64 / self.spans as f64)
    }
    pub fn block_avg(&self) -> Option<f64> {
        (self.blocks > 0).then(|| self.busy_ns as f64 / self.blocks as f64)
    }
    pub fn blocks_per_launch(&self) -> Option<f64> {
        (self.launches > 0).then(|| self.blocks as f64 / self.launches as f64)
    }
    /// SMs that ran a block, and the busiest SM against the mean.
    pub fn sm_balance(&self, n_sm: u32) -> (usize, Option<f64>) {
        let used = self.sm.len();
        let sum: u64 = self.sm.values().sum();
        let max = self.sm.values().copied().max().unwrap_or(0);
        let mean = sum as f64 / n_sm.max(1) as f64;
        (used, (mean > 0.0).then(|| max as f64 / mean))
    }
}

pub struct Tracker {
    window: u64,
    pub history: BTreeMap<String, VecDeque<Reading>>,
    pub first: BTreeMap<String, u64>,
    pub info: BTreeMap<String, Info>,
    pub order: Vec<String>,
    pub now: u64,
    pub lines: u64,
}

impl Tracker {
    pub fn new(window: u64) -> Tracker {
        Tracker {
            window,
            history: BTreeMap::new(),
            first: BTreeMap::new(),
            info: BTreeMap::new(),
            order: Vec::new(),
            now: 0,
            lines: 0,
        }
    }

    fn known(&mut self, kernel: &str) {
        if !self.order.iter().any(|k| k == kernel) {
            self.order.push(kernel.to_string());
        }
    }

    pub fn feed_kernel(&mut self, kernel: String, info: Info) {
        self.known(&kernel);
        self.info.insert(kernel, info);
    }

    /// Feed one line of the trace, whichever kind it is.
    pub fn feed_line(&mut self, line: &str) -> bool {
        if let Some((k, info)) = parse_kernel(line) {
            self.feed_kernel(k, info);
            true
        } else if let Some(r) = parse(line) {
            self.feed(r);
            true
        } else {
            false
        }
    }

    pub fn feed(&mut self, r: Reading) {
        self.now = self.now.max(r.mono);
        self.lines += 1;
        self.known(&r.kernel);
        self.first.entry(r.kernel.clone()).or_insert(r.mono);
        let h = self.history.entry(r.kernel.clone()).or_default();
        h.push_back(r);
        // Keep one reading older than the window as the base of the rates.
        while h.len() > 2 && h[1].mono + self.window <= self.now {
            h.pop_front();
        }
    }

    /// Rates over the window, or totals since the probe started.
    pub fn rates(&self, kernel: &str, total: bool) -> Option<Rates> {
        let h = self.history.get(kernel)?;
        let new = h.back()?;
        let info = self
            .info
            .get(kernel)
            .cloned()
            .unwrap_or_else(|| describe_v2(kernel));
        let mut r = Rates {
            kernel: kernel.to_string(),
            info,
            grid: new.grid,
            threads: new.threads,
            clock_skew_ns: (new.end_gt > 0).then(|| new.end_gt as i64 - new.real as i64),
            ..Rates::default()
        };
        let zero = Reading {
            mono: *self.first.get(kernel).unwrap_or(&new.mono),
            ..Reading::default()
        };
        let old = if total {
            &zero
        } else {
            match h.front().filter(|o| o.mono < new.mono) {
                Some(o) => o,
                None => return Some(r),
            }
        };
        r.secs = new.mono.saturating_sub(old.mono) as f64 / 1e9;
        r.launches = new.launches.saturating_sub(old.launches);
        r.blocks = new.blocks.saturating_sub(old.blocks);
        r.busy_ns = new.busy_ns.saturating_sub(old.busy_ns);
        r.skipped = new.skipped.saturating_sub(old.skipped);
        r.spans = new.spans.saturating_sub(old.spans);
        r.span_ns = new.span_ns.saturating_sub(old.span_ns);
        r.hist = diff(&new.hist, &old.hist);
        r.khist = diff(&new.khist, &old.khist);
        r.sm = diff(&new.sm, &old.sm);
        Some(r)
    }
}

// --------------------------------------------------------------- the view --

/// How the kernel table is sorted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sort {
    Order,
    BlockTime,
    KernelTime,
    KernelP99,
    Launches,
    BlockP99,
}

pub const SORTS: [Sort; 6] = [
    Sort::Order,
    Sort::BlockTime,
    Sort::KernelTime,
    Sort::KernelP99,
    Sort::Launches,
    Sort::BlockP99,
];

impl Sort {
    pub fn name(self) -> &'static str {
        match self {
            Sort::Order => "order",
            Sort::BlockTime => "block-time",
            Sort::KernelTime => "kernel-time",
            Sort::KernelP99 => "kernel-p99",
            Sort::Launches => "launches",
            Sort::BlockP99 => "block-p99",
        }
    }
    pub fn parse(s: &str) -> Option<Sort> {
        SORTS.into_iter().find(|x| x.name() == s)
    }
    fn next(self) -> Sort {
        let i = SORTS.iter().position(|x| *x == self).unwrap_or(0);
        SORTS[(i + 1) % SORTS.len()]
    }
    fn key(self, r: &Rates) -> f64 {
        match self {
            Sort::Order => 0.0,
            Sort::BlockTime => r.busy_ns as f64,
            Sort::KernelTime => r.span_ns as f64,
            Sort::KernelP99 => hist_pct(&r.khist, 99.0).unwrap_or(0.0),
            Sort::Launches => r.launches as f64,
            Sort::BlockP99 => hist_pct(&r.hist, 99.0).unwrap_or(0.0),
        }
    }
}

/// What the person chose in the view.
#[derive(Clone, Debug)]
pub struct Ui {
    pub filter: String,
    pub editing: bool,
    pub sort: Sort,
    pub selected: usize,
    pub total: bool,
    /// Show the detail of every listed kernel, not only the selected one.
    pub all_details: bool,
}

impl Default for Ui {
    fn default() -> Ui {
        Ui {
            filter: String::new(),
            editing: false,
            sort: Sort::Order,
            selected: 0,
            total: false,
            all_details: false,
        }
    }
}

/// Every word of the filter must appear in the short name, the point, or the
/// kernel name (case does not matter).
pub fn matches(filter: &str, r: &Rates) -> bool {
    let hay = format!("{} {} {}", r.kernel, r.info.point, r.info.name).to_lowercase();
    filter
        .to_lowercase()
        .split_whitespace()
        .all(|w| hay.contains(w))
}

/// The kernels to list: filtered, then sorted.
pub fn listed(st: &Tracker, ui: &Ui) -> Vec<Rates> {
    let mut all: Vec<Rates> = st
        .order
        .iter()
        .filter_map(|k| st.rates(k, ui.total))
        .filter(|r| matches(&ui.filter, r))
        .collect();
    if ui.sort != Sort::Order {
        all.sort_by(|a, b| ui.sort.key(b).total_cmp(&ui.sort.key(a)));
    }
    all
}

fn dur(ns: Option<f64>) -> String {
    match ns {
        Some(v) if v >= 1e9 => format!("{:.2} s", v / 1e9),
        Some(v) if v >= 1e6 => format!("{:.1} ms", v / 1e6),
        Some(v) if v >= 1e4 => format!("{:.0} us", v / 1e3),
        Some(v) => format!("{:.1} us", v / 1e3),
        None => "-".into(),
    }
}

/// One character per SM, by how many blocks it ran relative to the busiest.
fn sm_strip(sm: &BTreeMap<u32, u64>, n_sm: u32, unicode: bool) -> String {
    const ASCII: [char; 9] = ['.', '1', '2', '3', '4', '5', '6', '7', '#'];
    const UNICODE: [char; 9] = ['·', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let ramp = if unicode { UNICODE } else { ASCII };
    let max = sm.values().copied().max().unwrap_or(0);
    (0..n_sm)
        .map(|i| match sm.get(&i) {
            None | Some(0) => ramp[0],
            Some(v) => ramp[(1 + (*v * 7 / max.max(1)) as usize).min(8)],
        })
        .collect()
}

/// A table column: its header, alignment, and how long it survives when the
/// terminal is narrow (higher stays longer).
struct Col {
    head: &'static str,
    right: bool,
    keep: u8,
}

/// Drop the columns with the lowest `keep` until the table fits `width`.
fn fit(cols: &[Col], rows: &[Vec<Cell>], width: usize) -> Vec<usize> {
    let w: Vec<usize> = cols
        .iter()
        .enumerate()
        .map(|(i, col)| {
            rows.iter()
                .map(|r| r[i].text.chars().count())
                .chain(std::iter::once(col.head.chars().count()))
                .max()
                .unwrap_or(0)
                + 3
        })
        .collect();
    let mut shown: Vec<usize> = (0..cols.len()).collect();
    while shown.iter().map(|i| w[*i]).sum::<usize>() + 1 > width && shown.len() > 2 {
        let drop = *shown
            .iter()
            .min_by_key(|i| (cols[**i].keep, usize::MAX - **i))
            .unwrap();
        shown.retain(|i| *i != drop);
    }
    shown
}

pub struct Frame<'a> {
    pub run: &'a str,
    pub status: String,
    pub width: usize,
    pub interactive: bool,
    pub gpu: Option<&'a gpu::Sample>,
    pub n_sm: Option<u32>,
}

pub fn render(st: &Tracker, look: &Look, f: &Frame, ui: &Ui, unicode: bool) -> Vec<Line<'static>> {
    let bold = Style::new().add_modifier(Modifier::BOLD);
    let dim = Style::new().fg(Color::DarkGray);
    let width = f.width.max(1);
    let list = listed(st, ui);
    let scope = if ui.total {
        "since start"
    } else {
        "per window"
    };
    let mut head = format!(
        " heidtrace top | {} | device probe | {}/{} kernels | {scope} | sort {} | {} ",
        f.run,
        list.len(),
        st.order.len(),
        ui.sort.name(),
        f.status
    );
    if !ui.filter.is_empty() {
        head.push_str(&format!("| /{} ", ui.filter));
    }
    let head: String = format!("{head:<width$}").chars().take(width).collect();
    let mut lines = vec![Line::from(Span::styled(
        head,
        Style::new()
            .fg(Color::Black)
            .bg(Color::Magenta)
            .add_modifier(Modifier::BOLD),
    ))];
    lines.push(match f.gpu {
        Some(s) => gpu::strip(s, unicode),
        None => Line::from(Span::styled(
            " no gpu.csv next to the trace (scripts/run.sh records it when heidtrace is on PATH)",
            dim,
        )),
    });
    lines.push(Line::raw(""));

    let n_sm = f.n_sm.unwrap_or_else(|| {
        list.iter()
            .filter_map(|r| r.sm.keys().next_back().map(|k| k + 1))
            .max()
            .unwrap_or(0)
    });
    let selected = ui.selected.min(list.len().saturating_sub(1));
    let busy_all: u64 = list.iter().map(|r| r.busy_ns).sum();

    // ---- the kernel table
    let launches_head = if ui.total { "launches" } else { "launch/s" };
    let time_head = if ui.total { "block time" } else { "block s/s" };
    let cols = [
        Col {
            head: "",
            right: false,
            keep: 9,
        },
        Col {
            head: "pt",
            right: false,
            keep: 8,
        },
        Col {
            head: "kernel",
            right: false,
            keep: 9,
        },
        Col {
            head: launches_head,
            right: true,
            keep: 7,
        },
        Col {
            head: "kernel avg",
            right: true,
            keep: 6,
        },
        Col {
            head: "kernel p50",
            right: true,
            keep: 3,
        },
        Col {
            head: "kernel p99",
            right: true,
            keep: 6,
        },
        Col {
            head: "grid",
            right: true,
            keep: 5,
        },
        Col {
            head: "thr/blk",
            right: true,
            keep: 2,
        },
        Col {
            head: "block p50",
            right: true,
            keep: 4,
        },
        Col {
            head: "block p99",
            right: true,
            keep: 5,
        },
        Col {
            head: time_head,
            right: true,
            keep: 7,
        },
        Col {
            head: "share",
            right: true,
            keep: 6,
        },
        Col {
            head: "SMs",
            right: true,
            keep: 3,
        },
        Col {
            head: "skipped",
            right: true,
            keep: 1,
        },
        Col {
            head: "full name",
            right: false,
            keep: 0,
        },
    ];
    let rows: Vec<Vec<Cell>> = list
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let sel = f.interactive && i == selected;
            let mark = if sel { ">" } else { " " };
            let name_style = if sel {
                bold.add_modifier(Modifier::REVERSED)
            } else {
                bold
            };
            let (used, _) = r.sm_balance(n_sm);
            vec![
                cs(mark, bold),
                cs(&r.info.point, bold),
                cs(&r.kernel, name_style),
                c(if ui.total {
                    thousands(r.launches)
                } else {
                    format!("{:.0}", r.per_s(r.launches))
                }),
                c(dur(r.kernel_avg())),
                c(dur(hist_pct(&r.khist, 50.0))),
                c(dur(hist_pct(&r.khist, 99.0))),
                c(if r.grid > 0 {
                    thousands(r.grid)
                } else {
                    format!("{:.0}", r.blocks_per_launch().unwrap_or(0.0))
                }),
                c(if r.threads > 0 {
                    r.threads.to_string()
                } else {
                    "-".into()
                }),
                c(dur(hist_pct(&r.hist, 50.0))),
                c(dur(hist_pct(&r.hist, 99.0))),
                c(if ui.total {
                    dur(Some(r.busy_ns as f64))
                } else {
                    format!("{:.2}", r.per_s(r.busy_ns) / 1e9)
                }),
                c(if busy_all > 0 {
                    format!("{:.0}%", 100.0 * r.busy_ns as f64 / busy_all as f64)
                } else {
                    "-".into()
                }),
                c(format!("{used}/{n_sm}")),
                c(thousands(r.skipped)),
                cs(&r.info.name, dim),
            ]
        })
        .collect();
    lines.push(look.title(
        "KERNELS",
        "kernel = block 0 start to last block end; block time adds blocks that run at once",
    ));
    if list.is_empty() {
        let why = if st.order.is_empty() {
            "  waiting for the probe".to_string()
        } else {
            format!("  no kernel matches /{}", ui.filter)
        };
        lines.push(Line::from(Span::styled(why, dim)));
    } else {
        let shown = fit(&cols, &rows, width);
        let heads: Vec<&str> = shown.iter().map(|i| cols[*i].head).collect();
        let right: Vec<bool> = shown.iter().map(|i| cols[*i].right).collect();
        let rows: Vec<Vec<Cell>> = rows
            .into_iter()
            .map(|r| {
                let mut r: Vec<Option<Cell>> = r.into_iter().map(Some).collect();
                shown.iter().map(|i| r[*i].take().unwrap()).collect()
            })
            .collect();
        lines.extend(look.grid(&rows, Some(&heads), &right));
    }
    lines.push(Line::raw(""));

    // ---- details
    let detailed: Vec<&Rates> = if ui.all_details {
        list.iter().collect()
    } else {
        list.get(selected).into_iter().collect()
    };
    for r in detailed {
        lines.extend(detail(r, look, width, n_sm, ui.total, unicode));
        lines.push(Line::raw(""));
    }

    // ---- clocks
    let all: Vec<Rates> = st
        .order
        .iter()
        .filter_map(|k| st.rates(k, ui.total))
        .collect();
    let skew = all.iter().filter_map(|r| r.clock_skew_ns).next_back();
    lines.push(Line::from(vec![
        Span::styled(
            "CLOCKS",
            Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  globaltimer - CLOCK_REALTIME {} (includes up to one read interval)",
                skew.map(|s| format!("{:+.3} ms", s as f64 / 1e6))
                    .unwrap_or_else(|| "-".into())
            ),
            dim,
        ),
    ]));
    if f.interactive {
        let help = if ui.editing {
            format!(" search: {}_   Enter keep   Esc clear", ui.filter)
        } else {
            " q quit   / search   s sort   up/down select   t window/total   a all details   p pause   + - speed".into()
        };
        lines.push(Line::from(Span::styled(
            help,
            if ui.editing {
                Style::new().fg(Color::Yellow)
            } else {
                dim
            },
        )));
    }
    lines
}

/// The detail of one kernel: totals, both duration histograms, and its SMs.
fn detail(
    r: &Rates,
    look: &Look,
    width: usize,
    n_sm: u32,
    total: bool,
    unicode: bool,
) -> Vec<Line<'static>> {
    let dim = Style::new().fg(Color::DarkGray);
    let mut lines = vec![look.title(
        &format!("{} {}", r.info.point, r.kernel),
        &format!(
            "{}  ({})",
            r.info.name,
            if total { "since start" } else { "window" }
        ),
    )];
    let seen = if r.launches > 0 {
        format!(
            "{} of {} ({:.0}%)",
            thousands(r.spans),
            thousands(r.launches),
            100.0 * r.spans as f64 / r.launches as f64
        )
    } else {
        "-".into()
    };
    let (used, balance) = r.sm_balance(n_sm);
    lines.extend(look.grid(
        &[
            vec![
                c("launches"),
                c(thousands(r.launches)),
                c("kernel time"),
                c(dur((r.span_ns > 0).then_some(r.span_ns as f64))),
                c("launches timed"),
                c(seen),
            ],
            vec![
                c("blocks"),
                c(thousands(r.blocks)),
                c("block time"),
                c(dur((r.busy_ns > 0).then_some(r.busy_ns as f64))),
                c("block avg"),
                c(dur(r.block_avg())),
            ],
            vec![
                c("grid x threads"),
                c(if r.grid > 0 {
                    format!("{} x {}", thousands(r.grid), r.threads)
                } else {
                    "-".into()
                }),
                c("SMs used"),
                c(format!(
                    "{used}/{n_sm}, busiest {}",
                    balance
                        .map(|b| format!("{b:.1}x the mean"))
                        .unwrap_or_else(|| "-".into())
                )),
                c("block exits without start"),
                c(thousands(r.skipped)),
            ],
        ],
        None,
        &[false, true, false, true, false, true],
    ));

    // both histograms on one bucket axis
    let lo = r.hist.keys().chain(r.khist.keys()).min().copied();
    let hi = r.hist.keys().chain(r.khist.keys()).max().copied();
    if let (Some(lo), Some(hi)) = (lo, hi) {
        let bar_w = (width.saturating_sub(40) / 2).clamp(6, 30);
        let bar = |h: &BTreeMap<u32, u64>, b: u32| {
            let n = h.get(&b).copied().unwrap_or(0);
            let max = h.values().copied().max().unwrap_or(1).max(1);
            let w = ((n as f64 / max as f64) * bar_w as f64).ceil() as usize;
            let block = if unicode { "█" } else { "#" };
            format!(
                "{:<bar_w$} {}",
                block.repeat(w),
                if n > 0 { thousands(n) } else { String::new() }
            )
        };
        let green = Style::new().fg(Color::Green);
        let blue = Style::new().fg(Color::Blue);
        let rows: Vec<Vec<Cell>> = (lo..=hi)
            .map(|b| {
                vec![
                    c(dur(Some((1u64 << b) as f64))),
                    cs(bar(&r.khist, b), green),
                    cs(bar(&r.hist, b), blue),
                ]
            })
            .collect();
        lines.extend(look.grid(
            &rows,
            Some(&["from", "kernels", "blocks"]),
            &[true, false, false],
        ));
    } else {
        lines.push(Line::from(Span::styled("  no finished blocks yet", dim)));
    }
    let strip: String = sm_strip(&r.sm, n_sm, unicode)
        .chars()
        .take(width.saturating_sub(12).max(16))
        .collect();
    lines.push(Line::from(vec![
        Span::styled("  SM 0 -> ", dim),
        Span::styled(strip, Style::new().fg(Color::Blue)),
    ]));
    lines
}

// ------------------------------------------------------------------ main --

pub struct Options<'a> {
    pub file: &'a Path,
    pub interval: f64,
    pub window: f64,
    pub replay: bool,
    pub speed: f64,
    pub plain: bool,
    pub unicode: bool,
    pub color: Option<bool>,
    pub ui: Ui,
    /// Read the whole trace and print the totals once.
    pub summary: bool,
}

fn run_name(file: &Path) -> String {
    file.canonicalize()
        .ok()
        .and_then(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| file.display().to_string())
}

fn sm_count() -> Option<u32> {
    std::env::var("HEIDTRACE_SM_COUNT")
        .ok()
        .and_then(|v| v.parse().ok())
}

fn summary(o: &Options) -> Result<(), String> {
    let file = File::open(o.file).map_err(|e| format!("{}: {e}", o.file.display()))?;
    let mut st = Tracker::new((o.window * 1e9) as u64);
    for line in BufReader::new(file).lines() {
        st.feed_line(&line.map_err(|e| e.to_string())?);
    }
    if st.lines == 0 {
        return Err(format!(
            "{}: no gk lines (not a gpu-kernels trace?)",
            o.file.display()
        ));
    }
    let ui = Ui {
        total: true,
        all_details: true,
        ..o.ui.clone()
    };
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let (w, _) = plain_size();
    let gpus = GpuCsv::open(&o.file.parent().unwrap_or(Path::new(".")).join("gpu.csv"));
    let sample = gpus.and_then(|mut g| g.at(st.now));
    let f = Frame {
        run: &run_name(o.file),
        status: format!("{} reads", thousands(st.lines)),
        width: w as usize,
        interactive: false,
        gpu: sample.as_ref(),
        n_sm: sm_count(),
    };
    let color = o.color.unwrap_or(false);
    print!(
        "{}",
        to_ansi(&render(&st, &look, &f, &ui, o.unicode), color)
    );
    Ok(())
}

/// What a key press does. Returns false to quit.
fn on_key(ui: &mut Ui, code: KeyCode, shown: usize, replay: &mut Replay) -> bool {
    if ui.editing {
        match code {
            KeyCode::Enter => ui.editing = false,
            KeyCode::Esc => {
                ui.filter.clear();
                ui.editing = false;
            }
            KeyCode::Backspace => {
                ui.filter.pop();
            }
            KeyCode::Char(ch) => ui.filter.push(ch),
            _ => {}
        }
        ui.selected = 0;
        return true;
    }
    match code {
        KeyCode::Char('q') | KeyCode::Esc => return false,
        KeyCode::Char('/') => ui.editing = true,
        KeyCode::Char('c') => ui.filter.clear(),
        KeyCode::Char('s') => ui.sort = ui.sort.next(),
        KeyCode::Char('t') => ui.total = !ui.total,
        KeyCode::Char('a') => ui.all_details = !ui.all_details,
        KeyCode::Up | KeyCode::Char('k') => ui.selected = ui.selected.saturating_sub(1),
        KeyCode::Down | KeyCode::Char('j') => {
            ui.selected = (ui.selected + 1).min(shown.saturating_sub(1))
        }
        KeyCode::Char('p') => {
            replay.paused = !replay.paused;
            replay.base = None;
        }
        KeyCode::Char('+') | KeyCode::Char('=') => {
            replay.speed *= 2.0;
            replay.base = None;
        }
        KeyCode::Char('-') => {
            replay.speed = (replay.speed / 2.0).max(0.01);
            replay.base = None;
        }
        _ => {}
    }
    true
}

struct Replay {
    on: bool,
    speed: f64,
    paused: bool,
    /// Trace time and wall time that line up.
    base: Option<(u64, Instant)>,
}

pub fn run(o: Options) -> Result<(), String> {
    if o.summary {
        return summary(&o);
    }
    let file = File::open(o.file).map_err(|e| format!("{}: {e}", o.file.display()))?;
    let dir: PathBuf = o.file.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut gpus = GpuCsv::open(&dir.join("gpu.csv"));
    let run_name = run_name(o.file);
    let tty = io::stdout().is_terminal() && !o.plain;
    let color = o.color.unwrap_or(tty);
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let interval = Duration::from_secs_f64(o.interval.max(0.05));
    let mut reader = BufReader::new(file);
    let mut st = Tracker::new((o.window * 1e9) as u64);
    let mut ui = o.ui.clone();
    if !tty {
        ui.all_details = true;
    }
    let mut replay = Replay {
        on: o.replay,
        speed: o.speed.max(0.01),
        paused: false,
        base: None,
    };
    let mut pending: Option<Reading> = None;
    let mut line = String::new();
    let mut carry = String::new();
    let mut last_data = Instant::now();
    let mut terminal = if tty { Some(ratatui::init()) } else { None };
    let mut out = io::stdout();

    let result = (|| -> Result<(), String> {
        loop {
            // ---- read what is due
            let mut eof = false;
            loop {
                if let Some(r) = pending.take() {
                    if replay.on {
                        if replay.paused {
                            pending = Some(r);
                            break;
                        }
                        let (b, wall) = *replay.base.get_or_insert((r.mono, Instant::now()));
                        let due = wall
                            + Duration::from_secs_f64(
                                r.mono.saturating_sub(b) as f64 / 1e9 / replay.speed,
                            );
                        if due > Instant::now() {
                            pending = Some(r);
                            break;
                        }
                    }
                    st.feed(r);
                    continue;
                }
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(_) => {}
                    Err(e) => return Err(e.to_string()),
                }
                carry.push_str(&line);
                if !carry.ends_with('\n') {
                    continue;
                }
                let text = std::mem::take(&mut carry);
                if let Some((k, info)) = parse_kernel(&text) {
                    st.feed_kernel(k, info);
                } else if let Some(r) = parse(&text) {
                    last_data = Instant::now();
                    pending = Some(r);
                }
            }
            let finished = replay.on && eof && pending.is_none();
            let sample = gpus.as_mut().and_then(|g| g.at(st.now));
            let status = if replay.on {
                if finished {
                    "REPLAY finished".into()
                } else if replay.paused {
                    "REPLAY paused".into()
                } else {
                    format!("REPLAY x{}", replay.speed)
                }
            } else if last_data.elapsed().as_secs_f64() > 3.0 {
                format!(
                    "LIVE, no data for {:.0} s",
                    last_data.elapsed().as_secs_f64()
                )
            } else {
                "LIVE".into()
            };
            if let Some(t) = terminal.as_mut() {
                t.draw(|frame| {
                    let area = frame.area();
                    let f = Frame {
                        run: &run_name,
                        status: status.clone(),
                        width: area.width as usize,
                        interactive: true,
                        gpu: sample.as_ref(),
                        n_sm: sm_count(),
                    };
                    frame.render_widget(
                        Paragraph::new(render(&st, &look, &f, &ui, o.unicode)),
                        area,
                    );
                })
                .map_err(|e| e.to_string())?;
            } else {
                let (w, _) = plain_size();
                let f = Frame {
                    run: &run_name,
                    status,
                    width: w as usize,
                    interactive: false,
                    gpu: sample.as_ref(),
                    n_sm: sm_count(),
                };
                let text = to_ansi(&render(&st, &look, &f, &ui, o.unicode), color)
                    + &"-".repeat(40)
                    + "\n";
                if out
                    .write_all(text.as_bytes())
                    .and_then(|_| out.flush())
                    .is_err()
                {
                    return Ok(());
                }
                if finished || (!replay.on && eof) {
                    return Ok(());
                }
            }
            // ---- wait, watching keys; a key redraws at once
            let end = Instant::now() + interval;
            while Instant::now() < end {
                if tty {
                    if term::poll(Duration::from_millis(50)).map_err(|e| e.to_string())? {
                        if let TermEvent::Key(k) = term::read().map_err(|e| e.to_string())? {
                            if k.kind == KeyEventKind::Press {
                                let shown = listed(&st, &ui).len();
                                if !on_key(&mut ui, k.code, shown, &mut replay) {
                                    return Ok(());
                                }
                                break;
                            }
                        }
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    })();
    if terminal.is_some() {
        ratatui::restore();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str =
        "gk mono=2000000000 real=1700000000000000000 k=attn3d launches=10 blocks=640 \
busy_ns=6400000 skipped=2 launch_gt=1700000000000100000 end_gt=1700000000000200000 spans=9 \
span_ns=90000 grid=64 threads=128 hist=13:600,14:40 khist=13:9 sm=0:20,39:30\n";

    #[test]
    fn parses_a_line() {
        let r = parse(LINE).unwrap();
        assert_eq!(r.kernel, "attn3d");
        assert_eq!(r.blocks, 640);
        assert_eq!((r.spans, r.span_ns, r.grid, r.threads), (9, 90000, 64, 128));
        assert_eq!(r.hist.get(&13), Some(&600));
        assert_eq!(r.khist.get(&13), Some(&9));
        assert_eq!(r.sm.get(&39), Some(&30));
        assert!(parse("gk-format 3").is_none());
        let empty = parse("gk mono=1 real=1 k=cache launches=0 blocks=0 busy_ns=0 skipped=0 launch_gt=0 end_gt=0 hist=- sm=-").unwrap();
        assert!(empty.hist.is_empty() && empty.khist.is_empty());
    }

    #[test]
    fn kernel_lines_name_the_kernels() {
        let mut st = Tracker::new(1_000_000_000);
        assert!(st.feed_line("gk-kernel k=attn3d point=G1 name=kernel_unified_attention_3d"));
        assert!(st.feed_line(LINE));
        assert!(!st.feed_line("gk-format 3"));
        let r = st.rates("attn3d", true).unwrap();
        assert_eq!(r.info.point, "G1");
        assert_eq!(r.info.name, "kernel_unified_attention_3d");
        // format 2 traces have no gk-kernel lines
        let mut st = Tracker::new(1);
        st.feed_line(&LINE.replace("attn3d", "cache"));
        assert_eq!(st.rates("cache", true).unwrap().info.point, "G2");
    }

    #[test]
    fn rates_over_the_window_and_since_start() {
        let mut st = Tracker::new(1_000_000_000);
        let mut a = parse(LINE).unwrap();
        st.feed(a.clone());
        a.mono += 1_000_000_000;
        a.launches += 5;
        a.blocks += 320;
        a.busy_ns += 3_200_000;
        a.spans += 5;
        a.span_ns += 50_000;
        a.hist.insert(13, 900);
        st.feed(a);
        let r = st.rates("attn3d", false).unwrap();
        assert_eq!((r.launches, r.blocks, r.spans), (5, 320, 5));
        assert!((r.secs - 1.0).abs() < 1e-9);
        assert_eq!(r.hist.get(&13), Some(&300));
        assert_eq!(r.hist.get(&14), None);
        assert_eq!(r.kernel_avg(), Some(10_000.0));
        assert_eq!(r.clock_skew_ns, Some(200_000));
        let t = st.rates("attn3d", true).unwrap();
        assert_eq!((t.launches, t.blocks, t.spans), (15, 960, 14));
        assert_eq!(t.hist.get(&14), Some(&40));
    }

    #[test]
    fn search_and_sort() {
        let mut st = Tracker::new(1_000_000_000);
        st.feed_line("gk-kernel k=attn2d point=G1 name=kernel_unified_attention_2d");
        st.feed_line("gk-kernel k=cache point=G2 name=reshape_and_cache_kernel_flash");
        st.feed_line(&LINE.replace("attn3d", "attn2d"));
        st.feed_line(
            &LINE
                .replace("attn3d", "cache")
                .replace("busy_ns=6400000", "busy_ns=9"),
        );
        let names =
            |ui: &Ui| -> Vec<String> { listed(&st, ui).into_iter().map(|r| r.kernel).collect() };
        let mut ui = Ui {
            total: true,
            ..Ui::default()
        };
        assert_eq!(names(&ui), ["attn2d", "cache"]);
        ui.filter = "g2".into();
        assert_eq!(names(&ui), ["cache"]);
        ui.filter = "unified 2D".into();
        assert_eq!(names(&ui), ["attn2d"]);
        ui.filter = "flash attn".into();
        assert!(names(&ui).is_empty());
        ui.filter.clear();
        ui.sort = Sort::BlockTime;
        assert_eq!(names(&ui), ["attn2d", "cache"]);
        assert_eq!(Sort::parse("kernel-p99"), Some(Sort::KernelP99));
        assert_eq!(Sort::BlockP99.next(), Sort::Order);
    }

    #[test]
    fn narrow_terminals_drop_the_least_needed_columns() {
        let cols = [
            Col {
                head: "kernel",
                right: false,
                keep: 9,
            },
            Col {
                head: "extra",
                right: false,
                keep: 0,
            },
            Col {
                head: "p99",
                right: true,
                keep: 5,
            },
        ];
        let rows = vec![vec![c("attn3d"), c("a long text here"), c("30 us")]];
        assert_eq!(fit(&cols, &rows, 200), [0, 1, 2]);
        assert_eq!(fit(&cols, &rows, 20), [0, 2]);
    }

    #[test]
    fn renders_without_a_terminal() {
        let mut st = Tracker::new(1_000_000_000);
        st.feed_line("gk-kernel k=attn3d point=G1 name=kernel_unified_attention_3d");
        st.feed_line(LINE);
        let look = Look { bx: BOX_ASCII };
        let f = Frame {
            run: "t",
            status: "LIVE".into(),
            width: 200,
            interactive: false,
            gpu: None,
            n_sm: Some(40),
        };
        let ui = Ui {
            total: true,
            all_details: true,
            ..Ui::default()
        };
        let text = to_ansi(&render(&st, &look, &f, &ui, false), false);
        assert!(text.contains("kernel_unified_attention_3d"));
        assert!(text.contains("9 of 10 (90%)"));
        assert!(text.contains("64 x 128"));
    }

    #[test]
    fn histogram_percentiles() {
        let mut h = BTreeMap::new();
        h.insert(10, 50); // 1024 to 2047 ns
        h.insert(12, 50); // 4096 to 8191 ns
        let p50 = hist_pct(&h, 50.0).unwrap();
        assert!((1024.0..=2048.0).contains(&p50));
        let p99 = hist_pct(&h, 99.0).unwrap();
        assert!((4096.0..=8192.0).contains(&p99));
        assert!(hist_pct(&BTreeMap::new(), 50.0).is_none());
    }

    #[test]
    fn sm_strip_scales_to_the_busiest() {
        let mut sm = BTreeMap::new();
        sm.insert(0, 10);
        sm.insert(2, 5);
        assert_eq!(sm_strip(&sm, 4, false), "#.4.");
    }
}
