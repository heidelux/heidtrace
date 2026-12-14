//! The device probe view: what happened inside the GPU kernels.
//!
//! `heidtrace top` switches to this view when the file it follows was written
//! by the gpu-kernels probe (it starts with `gk-format`). The probe prints
//! cumulative counters once per interval (see probes/gpu-kernels/gpu_kernels.c);
//! this module turns them into rates over a window:
//!
//! - launches and thread blocks per second for each probed kernel;
//! - block time: the sum of block durations per second of wall time, which
//!   can exceed one second because many blocks run at once;
//! - block duration percentiles from the log2 histogram;
//! - how the blocks spread over the SMs, one character per SM;
//! - the offset between the GPU %globaltimer and the host clock.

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
use crate::view::{c, cs, fmt, plain_size, thousands, to_ansi, Cell, Look, BOX_ASCII, BOX_UNICODE};

/// What each probed kernel is, for the view.
pub fn describe(kernel: &str) -> (&'static str, &'static str) {
    match kernel {
        "attn2d" => ("G1", "kernel_unified_attention_2d"),
        "attn3d" => ("G1", "kernel_unified_attention_3d"),
        "cache" => ("G2", "reshape_and_cache_kernel_flash"),
        _ => ("G?", "unknown kernel"),
    }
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
    pub hist: BTreeMap<u32, u64>,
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

pub fn parse(line: &str) -> Option<Reading> {
    let rest = line.trim_end().strip_prefix("gk ")?;
    let mut r = Reading::default();
    for field in rest.split(' ') {
        let (k, v) = field.split_once('=')?;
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
            "hist" => r.hist = pairs(v),
            "sm" => r.sm = pairs(v),
            _ => {}
        }
    }
    (!r.kernel.is_empty()).then_some(r)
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

/// Rates of one kernel over the window.
#[derive(Default)]
pub struct Rates {
    pub kernel: String,
    pub secs: f64,
    pub launches: u64,
    pub blocks: u64,
    pub busy_ns: u64,
    pub skipped: u64,
    pub hist: BTreeMap<u32, u64>,
    pub sm: BTreeMap<u32, u64>,
    pub total_launches: u64,
    /// GPU %globaltimer minus host CLOCK_REALTIME, from the latest read.
    pub clock_skew_ns: Option<i64>,
}

pub struct Tracker {
    window: u64,
    pub history: BTreeMap<String, VecDeque<Reading>>,
    pub order: Vec<String>,
    pub now: u64,
    pub lines: u64,
}

impl Tracker {
    pub fn new(window: u64) -> Tracker {
        Tracker {
            window,
            history: BTreeMap::new(),
            order: Vec::new(),
            now: 0,
            lines: 0,
        }
    }

    pub fn feed(&mut self, r: Reading) {
        self.now = self.now.max(r.mono);
        self.lines += 1;
        if !self.order.contains(&r.kernel) {
            self.order.push(r.kernel.clone());
        }
        let h = self.history.entry(r.kernel.clone()).or_default();
        h.push_back(r);
        // Keep one reading older than the window as the base of the rates.
        while h.len() > 2 && h[1].mono + self.window <= self.now {
            h.pop_front();
        }
    }

    pub fn rates(&self, kernel: &str) -> Option<Rates> {
        let h = self.history.get(kernel)?;
        let new = h.back()?;
        let mut r = Rates {
            kernel: kernel.to_string(),
            total_launches: new.launches,
            clock_skew_ns: (new.end_gt > 0).then(|| new.end_gt as i64 - new.real as i64),
            ..Rates::default()
        };
        let Some(old) = h.front().filter(|o| o.mono < new.mono) else {
            return Some(r);
        };
        r.secs = (new.mono - old.mono) as f64 / 1e9;
        r.launches = new.launches.saturating_sub(old.launches);
        r.blocks = new.blocks.saturating_sub(old.blocks);
        r.busy_ns = new.busy_ns.saturating_sub(old.busy_ns);
        r.skipped = new.skipped.saturating_sub(old.skipped);
        r.hist = diff(&new.hist, &old.hist);
        r.sm = diff(&new.sm, &old.sm);
        Some(r)
    }
}

// ---------------------------------------------------------------- render --

fn us(ns: Option<f64>) -> String {
    match ns {
        Some(v) if v >= 1e6 => format!("{:.1} ms", v / 1e6),
        Some(v) => format!("{:.0} us", v / 1e3),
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

pub struct Frame<'a> {
    pub run: &'a str,
    pub status: String,
    pub width: usize,
    pub help: Option<&'a str>,
    pub gpu: Option<&'a gpu::Sample>,
    pub n_sm: Option<u32>,
}

pub fn render(st: &Tracker, look: &Look, f: &Frame, unicode: bool) -> Vec<Line<'static>> {
    let bold = Style::new().add_modifier(Modifier::BOLD);
    let dim = Style::new().fg(Color::DarkGray);
    let green = Style::new().fg(Color::Green);
    let head = format!(
        " heidtrace top | {} | device probe G1 G2 | {} kernels | {} ",
        f.run,
        st.order.len(),
        f.status
    );
    let width = f.width.max(1);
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

    let all: Vec<Rates> = st.order.iter().filter_map(|k| st.rates(k)).collect();

    // ---- per kernel
    let rows: Vec<Vec<Cell>> = all
        .iter()
        .map(|r| {
            let (point, _) = describe(&r.kernel);
            let per_s = |v: u64| if r.secs > 0.0 { v as f64 / r.secs } else { 0.0 };
            let mean = (r.blocks > 0).then(|| r.busy_ns as f64 / r.blocks as f64);
            let per_launch = (r.launches > 0).then(|| r.blocks as f64 / r.launches as f64);
            vec![
                cs(point, bold),
                cs(&r.kernel, bold),
                c(thousands(per_s(r.launches).round() as u64)),
                c(thousands(per_s(r.blocks).round() as u64)),
                c(fmt(per_launch, 0)),
                c(us(mean)),
                c(us(hist_pct(&r.hist, 50.0))),
                c(us(hist_pct(&r.hist, 99.0))),
                c(format!("{:.2} s/s", per_s(r.busy_ns) / 1e9)),
                c(thousands(r.total_launches)),
            ]
        })
        .collect();
    lines.push(look.title(
        "KERNELS",
        "per second over the window; block time adds up the blocks that run at once",
    ));
    lines.extend(look.grid(
        &rows,
        Some(&[
            "",
            "kernel",
            "launch/s",
            "blocks/s",
            "blocks/launch",
            "block avg",
            "block p50",
            "block p99",
            "block time",
            "launches",
        ]),
        &[false, false, true, true, true, true, true, true, true, true],
    ));
    lines.push(Line::raw(""));

    // ---- block durations
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let lo = all
        .iter()
        .filter_map(|r| r.hist.keys().next().copied())
        .min();
    let hi = all
        .iter()
        .filter_map(|r| r.hist.keys().next_back().copied())
        .max();
    if let (Some(lo), Some(hi)) = (lo, hi) {
        let bar_w = width.saturating_sub(40).clamp(10, 50);
        for b in lo..=hi {
            let mut row = vec![c(us(Some((1u64 << b) as f64)))];
            for r in &all {
                let n = r.hist.get(&b).copied().unwrap_or(0);
                let max = r.hist.values().copied().max().unwrap_or(1).max(1);
                let w =
                    ((n as f64 / max as f64) * (bar_w / all.len().max(1)) as f64).round() as usize;
                let bar = if unicode { "█" } else { "#" }.repeat(w);
                row.push(cs(
                    format!("{bar} {}", if n > 0 { thousands(n) } else { String::new() }),
                    green,
                ));
            }
            rows.push(row);
        }
    }
    lines.push(look.title("BLOCK DURATION", "blocks per log2 bucket, from"));
    if rows.is_empty() {
        lines.push(Line::from(Span::styled("  no blocks in the window", dim)));
    } else {
        let mut head: Vec<&str> = vec!["from"];
        head.extend(all.iter().map(|r| r.kernel.as_str()));
        let right: Vec<bool> = std::iter::once(true)
            .chain(all.iter().map(|_| false))
            .collect();
        lines.extend(look.grid(&rows, Some(&head), &right));
    }
    lines.push(Line::raw(""));

    // ---- SM spread
    let n_sm = f.n_sm.unwrap_or_else(|| {
        all.iter()
            .filter_map(|r| r.sm.keys().next_back().map(|k| k + 1))
            .max()
            .unwrap_or(0)
    });
    let rows: Vec<Vec<Cell>> = all
        .iter()
        .map(|r| {
            let used = r.sm.len();
            let max = r.sm.values().copied().max().unwrap_or(0);
            let mean = if used > 0 {
                r.sm.values().sum::<u64>() as f64 / n_sm.max(1) as f64
            } else {
                0.0
            };
            let shown: usize = width.saturating_sub(42).max(16);
            let strip: String = sm_strip(&r.sm, n_sm, unicode).chars().take(shown).collect();
            vec![
                c(&r.kernel),
                c(format!("{used}/{n_sm}")),
                c(if mean > 0.0 {
                    format!("{:.1}x", max as f64 / mean)
                } else {
                    "-".into()
                }),
                cs(strip, Style::new().fg(Color::Blue)),
            ]
        })
        .collect();
    lines.push(look.title(
        "SM SPREAD",
        "blocks per SM in the window, one character per SM (busiest = #)",
    ));
    lines.extend(look.grid(
        &rows,
        Some(&["kernel", "SMs used", "max/mean", "SM 0 ->"]),
        &[false, true, true, false],
    ));
    lines.push(Line::raw(""));

    // ---- clocks and checks
    let skew = all.iter().filter_map(|r| r.clock_skew_ns).next_back();
    let skipped: u64 = all.iter().map(|r| r.skipped).sum();
    let blocks: u64 = all.iter().map(|r| r.blocks).sum();
    lines.push(look.title("CLOCKS", "GPU %globaltimer against the host"));
    lines.extend(look.grid(
        &[vec![
                c("globaltimer - CLOCK_REALTIME"),
                c(skew
                    .map(|s| {
                        format!(
                            "{:+.3} ms (includes up to one read interval)",
                            s as f64 / 1e6
                        )
                    })
                    .unwrap_or_else(|| "-".into())),
                c("block exits without a start"),
                c(if blocks + skipped > 0 {
                    format!(
                        "{} ({:.1}%)",
                        thousands(skipped),
                        100.0 * skipped as f64 / (blocks.max(1)) as f64
                    )
                } else {
                    "-".into()
                }),
            ]],
        None,
        &[false, true, false, true],
    ));
    if let Some(h) = f.help {
        lines.push(Line::from(Span::styled(h.to_string(), dim)));
    }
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
}

pub fn run(o: Options) -> Result<(), String> {
    let file = File::open(o.file).map_err(|e| format!("{}: {e}", o.file.display()))?;
    let dir: PathBuf = o.file.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut gpus = GpuCsv::open(&dir.join("gpu.csv"));
    let run_name = o
        .file
        .canonicalize()
        .ok()
        .and_then(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| o.file.display().to_string());
    let tty = io::stdout().is_terminal() && !o.plain;
    let color = o.color.unwrap_or(tty);
    let look = Look {
        bx: if o.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let interval = Duration::from_secs_f64(o.interval.max(0.05));
    let mut reader = BufReader::new(file);
    let mut st = Tracker::new((o.window * 1e9) as u64);
    let mut pending: Option<Reading> = None;
    let mut base: Option<(u64, Instant)> = None;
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
                    if o.replay {
                        let (b, wall) = *base.get_or_insert((r.mono, Instant::now()));
                        let due = wall
                            + Duration::from_secs_f64(
                                r.mono.saturating_sub(b) as f64 / 1e9 / o.speed,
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
                if let Some(r) = parse(&std::mem::take(&mut carry)) {
                    last_data = Instant::now();
                    pending = Some(r);
                }
            }
            let finished = o.replay && eof && pending.is_none();
            let sample = gpus.as_mut().and_then(|g| g.at(st.now));
            let n_sm = std::env::var("HEIDTRACE_SM_COUNT")
                .ok()
                .and_then(|v| v.parse().ok());
            let status = if o.replay {
                if finished {
                    "REPLAY finished".into()
                } else {
                    format!("REPLAY x{}", o.speed)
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
                        help: Some("q quit"),
                        gpu: sample.as_ref(),
                        n_sm,
                    };
                    frame.render_widget(Paragraph::new(render(&st, &look, &f, o.unicode)), area);
                })
                .map_err(|e| e.to_string())?;
            } else {
                let (w, _) = plain_size();
                let f = Frame {
                    run: &run_name,
                    status,
                    width: w as usize,
                    help: None,
                    gpu: sample.as_ref(),
                    n_sm,
                };
                let text =
                    to_ansi(&render(&st, &look, &f, o.unicode), color) + &"-".repeat(40) + "\n";
                if out
                    .write_all(text.as_bytes())
                    .and_then(|_| out.flush())
                    .is_err()
                {
                    return Ok(());
                }
                if finished || (!o.replay && eof) {
                    return Ok(());
                }
            }
            // ---- wait, watching keys
            let end = Instant::now() + interval;
            while Instant::now() < end {
                if tty {
                    if term::poll(Duration::from_millis(50)).map_err(|e| e.to_string())? {
                        if let TermEvent::Key(k) = term::read().map_err(|e| e.to_string())? {
                            if k.kind == KeyEventKind::Press
                                && matches!(k.code, KeyCode::Char('q') | KeyCode::Esc)
                            {
                                return Ok(());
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

    const LINE: &str = "gk mono=2000000000 real=1700000000000000000 k=attn3d launches=10 blocks=640 \
busy_ns=6400000 skipped=2 launch_gt=1700000000000100000 end_gt=1700000000000200000 hist=13:600,14:40 sm=0:20,39:30\n";

    #[test]
    fn parses_a_line() {
        let r = parse(LINE).unwrap();
        assert_eq!(r.kernel, "attn3d");
        assert_eq!(r.blocks, 640);
        assert_eq!(r.hist.get(&13), Some(&600));
        assert_eq!(r.sm.get(&39), Some(&30));
        assert!(parse("gk-format 2").is_none());
        let empty = parse("gk mono=1 real=1 k=cache launches=0 blocks=0 busy_ns=0 skipped=0 launch_gt=0 end_gt=0 hist=- sm=-").unwrap();
        assert!(empty.hist.is_empty());
    }

    #[test]
    fn rates_over_the_window() {
        let mut st = Tracker::new(1_000_000_000);
        let mut a = parse(LINE).unwrap();
        st.feed(a.clone());
        a.mono += 1_000_000_000;
        a.launches += 5;
        a.blocks += 320;
        a.busy_ns += 3_200_000;
        a.hist.insert(13, 900);
        st.feed(a);
        let r = st.rates("attn3d").unwrap();
        assert_eq!(r.launches, 5);
        assert_eq!(r.blocks, 320);
        assert!((r.secs - 1.0).abs() < 1e-9);
        assert_eq!(r.hist.get(&13), Some(&300));
        assert_eq!(r.hist.get(&14), None);
        assert_eq!(r.clock_skew_ns, Some(200_000));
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
