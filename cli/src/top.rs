//! `heidtrace top <probe.out>`: live view of a host-events trace.
//!
//! Follow the probe.out file of a running `scripts/run.sh host-events` run.
//! The view shows engine steps (T2 to T5), the most recent steps with the
//! batch size on the GPU side and the connections that got data after them
//! (T1), every open client connection, and the kernels launched outside CUDA
//! graphs. `--replay` plays a finished file in its own time and skips the
//! start-up until the first client connects.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{
    self as term, Event as TermEvent, KeyCode, KeyEventKind, KeyModifiers,
};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::event::{parse_line, Event, Kind, Names};

pub struct Options {
    pub file: PathBuf,
    pub interval: f64,
    pub window: f64,
    pub replay: bool,
    pub speed: f64,
    pub plain: bool,
    pub unicode: bool,
    pub color: Option<bool>,
    /// Print one frame per this many ms of trace time, each after a
    /// `@frame <ns>` line, instead of following the file in real time.
    pub frames: Option<f64>,
}

// ------------------------------------------------------------------- state --

#[derive(Default, Clone)]
struct Step {
    t_start: u64,
    t_end: u64,
    wait: u64,
    n: u64,
    launch: u32,
    graph: u32,
    htod: u32,
    ports: Vec<u64>,
    joined: u32,
}

struct Conn {
    obj: u64,
    t_accept: u64,
    port: Option<u64>,
    sends: u32,
    t_first: Option<u64>,
    t_last: Option<u64>,
    max_gap: u64,
    recent: VecDeque<u64>,
    t_close: Option<u64>,
}

const MAX_STEPS: usize = 5000;

struct Tracker {
    window: u64,
    launches_by_pid: HashMap<u32, u64>,
    engine: Option<u32>,
    api: Option<u32>,
    t_first_event: Option<u64>,
    t_serving: Option<u64>,
    now: u64,
    n_events: u64,
    event_times: VecDeque<u64>,
    cur: Option<Step>,
    dtoh: u64,
    sync_enter: Option<u64>,
    steps: VecDeque<Step>,
    n_steps: u64,
    htod_hist: HashMap<u32, u64>,
    recent_launches: VecDeque<(u64, u64)>,
    conns: Vec<Conn>,
    by_handle: HashMap<u64, usize>,
    by_obj: HashMap<u64, usize>,
    closed: VecDeque<usize>,
}

impl Tracker {
    fn new(window: u64) -> Self {
        Tracker {
            window,
            launches_by_pid: HashMap::new(),
            engine: None,
            api: None,
            t_first_event: None,
            t_serving: None,
            now: 0,
            n_events: 0,
            event_times: VecDeque::new(),
            cur: None,
            dtoh: 0,
            sync_enter: None,
            steps: VecDeque::new(),
            n_steps: 0,
            htod_hist: HashMap::new(),
            recent_launches: VecDeque::new(),
            conns: Vec::new(),
            by_handle: HashMap::new(),
            by_obj: HashMap::new(),
            closed: VecDeque::new(),
        }
    }

    fn feed(&mut self, e: &Event) {
        self.n_events += 1;
        self.now = self.now.max(e.ts);
        self.t_first_event.get_or_insert(e.ts);
        self.event_times.push_back(e.ts);
        if self.n_events.is_multiple_of(4096) {
            self.trim();
        }

        if e.kind.is_launch() || e.kind == Kind::GraphLaunch {
            let n = self.launches_by_pid.entry(e.pid).or_default();
            *n += 1;
            let n = *n;
            match self.engine {
                None => self.engine = Some(e.pid),
                Some(p) if p != e.pid && n > self.launches_by_pid[&p] => self.engine = Some(e.pid),
                _ => {}
            }
        }
        if Some(e.pid) == self.engine {
            self.feed_engine(e);
        }
        if e.kind.is_conn() {
            self.feed_conn(e);
        }
    }

    fn feed_engine(&mut self, e: &Event) {
        // A step starts at its first event, so idle time between steps is not
        // counted.
        let cur = self.cur.get_or_insert_with(|| Step {
            t_start: e.ts,
            ..Default::default()
        });
        match e.kind {
            Kind::Launch | Kind::LaunchEx => {
                cur.launch += 1;
                self.recent_launches.push_back((e.ts, e.a[0]));
            }
            Kind::GraphLaunch => cur.graph += 1,
            Kind::MemcpyHtod => cur.htod += 1,
            Kind::MemcpyDtoh => self.dtoh = e.a[1],
            k if k.is_sync_enter() => self.sync_enter = Some(e.ts),
            k if k.is_sync_exit() && self.dtoh > 0 && self.sync_enter.is_some() => {
                let mut s = self.cur.take().unwrap_or_default();
                s.t_end = e.ts;
                s.wait = e.ts.saturating_sub(self.sync_enter.take().unwrap_or(e.ts));
                s.n = self.dtoh / 8;
                *self.htod_hist.entry(s.htod).or_default() += 1;
                self.steps.push_back(s);
                if self.steps.len() > MAX_STEPS {
                    self.steps.pop_front();
                }
                self.n_steps += 1;
                self.dtoh = 0;
            }
            _ => {}
        }
    }

    fn feed_conn(&mut self, e: &Event) {
        match e.kind {
            Kind::Accept => {
                self.api = Some(e.pid);
                self.t_serving.get_or_insert(e.ts);
                self.conns.push(Conn {
                    obj: e.a[2],
                    t_accept: e.ts,
                    port: None,
                    sends: 0,
                    t_first: None,
                    t_last: None,
                    max_gap: 0,
                    recent: VecDeque::new(),
                    t_close: None,
                });
                let i = self.conns.len() - 1;
                self.by_handle.insert(e.a[0], i);
                self.by_obj.insert(e.a[2], i);
            }
            Kind::Peer => {
                if let Some(&i) = self.by_handle.get(&e.a[0]) {
                    self.conns[i].port = Some(e.a[1]);
                }
            }
            Kind::Send => {
                let Some(&i) = self.by_obj.get(&e.a[0]) else {
                    return;
                };
                let c = &mut self.conns[i];
                c.sends += 1;
                if c.sends == 1 {
                    return; // HTTP response head, written before the engine runs the request
                }
                let first = c.t_first.is_none();
                if first {
                    c.t_first = Some(e.ts);
                } else if let Some(t) = c.t_last {
                    c.max_gap = c.max_gap.max(e.ts.saturating_sub(t));
                }
                c.t_last = Some(e.ts);
                c.recent.push_back(e.ts);
                let port = c.port;
                if let Some(s) = self.steps.back_mut() {
                    if first {
                        s.joined += 1;
                    }
                    if let Some(p) = port {
                        if !s.ports.contains(&p) {
                            s.ports.push(p);
                        }
                    }
                }
            }
            Kind::Close => {
                if let Some(i) = self.by_handle.remove(&e.a[0]) {
                    let obj = self.conns[i].obj;
                    if self.by_obj.get(&obj) == Some(&i) {
                        self.by_obj.remove(&obj);
                    }
                    self.conns[i].t_close = Some(e.ts);
                    self.closed.push_back(i);
                    if self.closed.len() > 200 {
                        self.closed.pop_front();
                    }
                }
            }
            _ => {}
        }
    }

    fn trim(&mut self) {
        let edge = self.now.saturating_sub(self.window);
        while self.event_times.front().is_some_and(|&t| t < edge) {
            self.event_times.pop_front();
        }
        while self.recent_launches.front().is_some_and(|&(t, _)| t < edge) {
            self.recent_launches.pop_front();
        }
        for &i in self.by_handle.values() {
            let c = &mut self.conns[i];
            while c.recent.front().is_some_and(|&t| t < edge) {
                c.recent.pop_front();
            }
        }
    }
}

// ------------------------------------------------------------------ tables --

const BOX_ASCII: [&str; 11] = ["+", "+", "+", "+", "+", "+", "+", "+", "+", "-", "|"];
const BOX_UNICODE: [&str; 11] = ["┌", "┬", "┐", "├", "┼", "┤", "└", "┴", "┘", "─", "│"];

struct Cell {
    text: String,
    style: Style,
}

fn c(text: impl ToString) -> Cell {
    Cell {
        text: text.to_string(),
        style: Style::new(),
    }
}

fn cs(text: impl ToString, style: Style) -> Cell {
    Cell {
        text: text.to_string(),
        style,
    }
}

struct Look {
    bx: [&'static str; 11],
}

impl Look {
    fn title(&self, name: &str, detail: &str) -> Line<'static> {
        Line::from(vec![
            Span::styled(
                name.to_string(),
                Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(detail.to_string(), Style::new().fg(Color::DarkGray)),
        ])
    }

    /// A framed table. `right` says which columns are right-aligned.
    fn grid(
        &self,
        rows: &[Vec<Cell>],
        headers: Option<&[&str]>,
        right: &[bool],
    ) -> Vec<Line<'static>> {
        let b = self.bx;
        let ncol = headers
            .map(|h| h.len())
            .unwrap_or_else(|| rows.first().map(Vec::len).unwrap_or(0));
        let mut w = vec![0usize; ncol];
        if let Some(h) = headers {
            for (i, x) in h.iter().enumerate() {
                w[i] = w[i].max(x.chars().count());
            }
        }
        for r in rows {
            for (i, cell) in r.iter().enumerate() {
                w[i] = w[i].max(cell.text.chars().count());
            }
        }
        let border = Style::new().fg(Color::DarkGray);
        let rule = |l: usize, m: usize, r: usize| {
            let parts: Vec<String> = w.iter().map(|wi| b[9].repeat(wi + 2)).collect();
            Line::from(Span::styled(
                format!("{}{}{}", b[l], parts.join(b[m]), b[r]),
                border,
            ))
        };
        let line = |cells: Vec<(String, Style)>| {
            let mut spans = vec![Span::styled(b[10], border)];
            for (i, (text, style)) in cells.into_iter().enumerate() {
                let padded = if right[i] {
                    format!("{text:>0$}", w[i])
                } else {
                    format!("{text:<0$}", w[i])
                };
                spans.push(Span::raw(" "));
                spans.push(Span::styled(padded, style));
                spans.push(Span::raw(" "));
                spans.push(Span::styled(b[10], border));
            }
            Line::from(spans)
        };

        let mut out = vec![rule(0, 1, 2)];
        if let Some(h) = headers {
            let bold = Style::new().add_modifier(Modifier::BOLD);
            out.push(line(h.iter().map(|x| (x.to_string(), bold)).collect()));
            out.push(rule(3, 4, 5));
        }
        for r in rows {
            out.push(line(
                r.iter()
                    .map(|cell| (cell.text.clone(), cell.style))
                    .collect(),
            ));
        }
        out.push(rule(6, 7, 8));
        out
    }
}

// --------------------------------------------------------------- helpers --

fn pct(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let k = (v.len() - 1) as f64 * p / 100.0;
    let lo = k as usize;
    let hi = (lo + 1).min(v.len() - 1);
    Some(v[lo] + (v[hi] - v[lo]) * (k - lo as f64))
}

fn avg(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / n as f64)
}

fn fmt(v: Option<f64>, digits: usize) -> String {
    v.map(|x| format!("{x:.digits$}"))
        .unwrap_or_else(|| "-".into())
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ------------------------------------------------------------------ render --

struct Frame<'a> {
    run: &'a str,
    status: String,
    idle: f64,
    width: u16,
    height: u16,
    help: Option<&'a str>,
}

fn render(st: &mut Tracker, names: &mut Names, look: &Look, f: &Frame) -> Vec<Line<'static>> {
    st.trim();
    let width = f.width as usize;
    let win_s = st.window as f64 / 1e9;
    let t0 = st.t_serving.or(st.t_first_event).unwrap_or(0);
    let rel = |ts: u64| (ts as f64 - t0 as f64) / 1e9;
    let rate = if f.idle > win_s {
        0.0
    } else {
        st.event_times.len() as f64 / win_s
    };

    // Rows left for the two growing tables after the fixed parts of the frame.
    let room = (f.height as usize)
        .saturating_sub(1 + 33 + f.help.is_some() as usize)
        .max(6);
    let n_steps = (room / 2).clamp(3, 8);
    let max_conn = room.saturating_sub(n_steps).max(3);

    let green = Style::new().fg(Color::Green);
    let yellow = Style::new().fg(Color::Yellow);
    let red = Style::new().fg(Color::Red).add_modifier(Modifier::BOLD);
    let dim = Style::new().fg(Color::DarkGray);
    let bold = Style::new().add_modifier(Modifier::BOLD);

    let head = format!(
        " heidtrace top | {} | engine {} | api {} | {} events ({}/s) | {} ",
        f.run,
        st.engine
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into()),
        st.api.map(|p| p.to_string()).unwrap_or_else(|| "-".into()),
        thousands(st.n_events),
        thousands(rate.round() as u64),
        f.status
    );
    let head: String = format!("{head:<width$}")
        .chars()
        .take(width.max(1))
        .collect();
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

    // ---- engine summary
    // Once clients connect, start-up steps (warm-up, compilation, graph
    // capture) are left out of the summary.
    let edge = st.now.saturating_sub(st.window);
    let recent: Vec<&Step> = st
        .steps
        .iter()
        .filter(|s| s.t_end >= edge && st.t_serving.is_none_or(|t| s.t_start >= t))
        .collect();
    let durs: Vec<f64> = recent
        .iter()
        .map(|s| (s.t_end - s.t_start) as f64 / 1e6)
        .collect();
    let busy: u64 = recent.iter().map(|s| s.t_end - s.t_start).sum();
    let wait: u64 = recent.iter().map(|s| s.wait).sum();
    let usual = st
        .htod_hist
        .iter()
        .max_by_key(|(v, n)| (**n, std::cmp::Reverse(**v)))
        .map(|(v, _)| *v);
    let p50 = pct(&durs, 50.0);
    let v = |s: String| cs(s, bold);
    let detail = if st.t_serving.is_some() {
        format!("last {win_s} s")
    } else {
        format!("last {win_s} s, start-up (no client yet)")
    };
    lines.push(look.title("ENGINE", &detail));
    lines.extend(look.grid(
        &[
            vec![
                c("steps/s"),
                v(fmt(Some(recent.len() as f64 / win_s), 0)),
                c("batch now"),
                v(recent.last().map(|s| s.n.to_string()).unwrap_or_else(|| "-".into())),
                c("batch avg"),
                v(fmt(avg(recent.iter().map(|s| s.n as f64)), 1)),
            ],
            vec![
                c("step ms p50"),
                v(fmt(p50, 1)),
                c("step ms p99"),
                v(fmt(pct(&durs, 99.0), 1)),
                c("step ms max"),
                v(fmt(durs.iter().copied().reduce(f64::max), 1)),
            ],
            vec![
                c("GPU wait"),
                v(if busy > 0 {
                    format!("{:.0}%", 100.0 * wait as f64 / busy as f64)
                } else {
                    "-".into()
                }),
                c("launches/step"),
                v(fmt(avg(recent.iter().map(|s| s.launch as f64)), 0)),
                c("graphs/step"),
                v(fmt(avg(recent.iter().map(|s| s.graph as f64)), 1)),
            ],
            vec![
                c("H2D/step"),
                v(fmt(avg(recent.iter().map(|s| s.htod as f64)), 1)),
                c("H2D plain step"),
                v(usual.map(|u| u.to_string()).unwrap_or_else(|| "-".into())),
                c("steps total"),
                v(thousands(st.n_steps)),
            ],
        ],
        None,
        &[false, true, false, true, false, true],
    ));
    lines.push(Line::raw(""));

    // ---- recent steps
    let all: Vec<&Step> = st.steps.iter().collect();
    let take = all.len().min(n_steps + 1);
    let shown = &all[all.len() - take..];
    let mut rows = Vec::new();
    for (i, s) in shown.iter().enumerate() {
        if i == 0 && take > n_steps {
            continue; // only used for the batch size before the first row
        }
        let prev_n = if i > 0 { Some(shown[i - 1].n) } else { None };
        let mut note: Vec<String> = Vec::new();
        let mut style = dim;
        if usual.is_some_and(|u| s.htod > u) {
            if s.joined > 0 {
                note.push(format!("+{} joined", s.joined));
                style = green;
            }
            if let Some(p) = prev_n.filter(|&p| s.n < p) {
                note.push(format!("-{} left", p - s.n));
                if s.joined == 0 {
                    style = yellow;
                }
            }
            if note.is_empty() {
                note.push("batch changed".into());
            }
        }
        if s.graph > 1 {
            note.push("piecewise graphs".into());
        }
        let latest = i == shown.len() - 1; // its data may not have been sent yet
        let conns = if latest || s.ports.len() as u64 == s.n {
            c(s.ports.len())
        } else {
            cs(format!("{} *", s.ports.len()), red)
        };
        let dur = (s.t_end - s.t_start) as f64 / 1e6;
        let index = st.n_steps - (shown.len() - i) as u64;
        let mut note = note.join(", ");
        note.truncate(32);
        rows.push(vec![
            c(index),
            c(format!("{:.2}", rel(s.t_end))),
            cs(
                format!("{dur:.1}"),
                if p50.is_some_and(|p| dur > 2.0 * p) {
                    yellow
                } else {
                    Style::new()
                },
            ),
            c(format!("{:.1}", s.wait as f64 / 1e6)),
            cs(s.n, bold),
            conns,
            c(s.launch),
            c(s.graph),
            c(s.htod),
            cs(note, style),
        ]);
    }
    lines.push(look.title(
        "RECENT STEPS",
        "batch = sequences on the GPU, conns = connections that got data after the step",
    ));
    lines.extend(look.grid(
        &rows,
        Some(&[
            "step", "t (s)", "ms", "wait ms", "batch", "conns", "launch", "graph", "H2D", "note",
        ]),
        &[true, true, true, true, true, true, true, true, true, false],
    ));
    lines.push(Line::raw(""));

    // ---- connections
    let close_edge = st.now.saturating_sub(5_000_000_000);
    let mut show: Vec<usize> = st.by_handle.values().copied().collect();
    show.extend(
        st.closed
            .iter()
            .copied()
            .filter(|&i| st.conns[i].t_close.is_some_and(|t| t >= close_edge)),
    );
    show.sort_by_key(|&i| st.conns[i].t_accept);
    show.dedup();
    let skip = show.len().saturating_sub(max_conn);
    let mut rows = Vec::new();
    for &i in &show[skip..] {
        let cn = &st.conns[i];
        let open = cn.t_close.is_none();
        let gap_ms = (cn.max_gap > 0).then(|| cn.max_gap as f64 / 1e6);
        rows.push(vec![
            c(cn.port.map(|p| p.to_string()).unwrap_or_else(|| "-".into())),
            if open {
                cs("open", green)
            } else {
                cs("closed", dim)
            },
            c(format!(
                "{:.2}",
                (cn.t_close.unwrap_or(st.now).saturating_sub(cn.t_accept)) as f64 / 1e9
            )),
            c(cn.sends.saturating_sub(1)),
            c(fmt(
                cn.t_first
                    .map(|t| t.saturating_sub(cn.t_accept) as f64 / 1e6),
                0,
            )),
            c(if open {
                format!("{:.0}", cn.recent.len() as f64 / win_s)
            } else {
                "-".into()
            }),
            c(fmt(
                cn.t_last
                    .filter(|_| open)
                    .map(|t| st.now.saturating_sub(t) as f64 / 1e6),
                0,
            )),
            cs(
                fmt(gap_ms, 0),
                if gap_ms.zip(p50).is_some_and(|(g, p)| g > 2.0 * p) {
                    yellow
                } else {
                    Style::new()
                },
            ),
        ]);
    }
    let mut detail = format!("{} open, {} accepted", st.by_handle.len(), st.conns.len());
    if skip > 0 {
        detail += &format!(", last {max_conn} shown");
    }
    lines.push(look.title("CONNECTIONS", &detail));
    lines.extend(look.grid(
        &rows,
        Some(&[
            "port",
            "state",
            "age (s)",
            "chunks",
            "first ms",
            "chunks/s",
            "since last ms",
            "max gap ms",
        ]),
        &[true, false, true, true, true, true, true, true],
    ));
    lines.push(Line::raw(""));

    // ---- kernels outside graphs
    let mut counts: HashMap<u64, u64> = HashMap::new();
    for &(_, h) in &st.recent_launches {
        *counts.entry(h).or_default() += 1;
    }
    let total: u64 = counts.values().sum();
    let mut top: Vec<(u64, u64)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.truncate(5);
    let kernel_names = names.resolve(&top.iter().map(|(h, _)| *h).collect::<Vec<_>>());
    let name_w = width.saturating_sub(16).max(20);
    let rows: Vec<Vec<Cell>> = top
        .iter()
        .zip(kernel_names)
        .map(|((_, n), name)| vec![c(n), c(name.chars().take(name_w).collect::<String>())])
        .collect();
    lines.push(look.title(
        "KERNELS OUTSIDE CUDA GRAPHS",
        &format!("last {win_s} s, {} launches", thousands(total)),
    ));
    lines.extend(look.grid(&rows, Some(&["count", "kernel"]), &[true, false]));

    if let Some(help) = f.help {
        lines.push(Line::from(Span::styled(help.to_string(), dim)));
    }
    lines
}

// ---------------------------------------------------------- plain output --

fn color_code(c: Color, bg: bool) -> String {
    let base = match c {
        Color::Black => 30,
        Color::Red => 31,
        Color::Green => 32,
        Color::Yellow => 33,
        Color::Blue => 34,
        Color::Magenta => 35,
        Color::Cyan => 36,
        Color::Gray => 37,
        Color::DarkGray => 90,
        Color::LightRed => 91,
        Color::LightGreen => 92,
        Color::LightYellow => 93,
        Color::LightBlue => 94,
        Color::LightMagenta => 95,
        Color::LightCyan => 96,
        Color::White => 97,
        Color::Rgb(r, g, b) => return format!("{};2;{r};{g};{b}", if bg { 48 } else { 38 }),
        Color::Indexed(i) => return format!("{};5;{i}", if bg { 48 } else { 38 }),
        Color::Reset => 39,
    };
    (base + if bg { 10 } else { 0 }).to_string()
}

fn to_ansi(lines: &[Line], color: bool) -> String {
    let mut out = String::new();
    for line in lines {
        for span in &line.spans {
            let st = span.style;
            let mut codes: Vec<String> = Vec::new();
            if color {
                if st.add_modifier.contains(Modifier::BOLD) {
                    codes.push("1".into());
                }
                if st.add_modifier.contains(Modifier::DIM) {
                    codes.push("2".into());
                }
                if st.add_modifier.contains(Modifier::REVERSED) {
                    codes.push("7".into());
                }
                if let Some(c) = st.fg {
                    codes.push(color_code(c, false));
                }
                if let Some(c) = st.bg {
                    codes.push(color_code(c, true));
                }
            }
            if codes.is_empty() {
                out.push_str(&span.content);
            } else {
                out.push_str(&format!("\x1b[{}m{}\x1b[0m", codes.join(";"), span.content));
            }
        }
        out.push('\n');
    }
    out
}

// -------------------------------------------------------------------- main --

fn open_wait(path: &PathBuf) -> io::Result<File> {
    let mut told = false;
    loop {
        match File::open(path) {
            Ok(f) => return Ok(f),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if !told {
                    eprintln!("waiting for {} ...", path.display());
                    told = true;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(e) => return Err(e),
        }
    }
}

pub fn run(opts: Options) -> Result<(), String> {
    if let Some(ms) = opts.frames {
        return frames(&opts, (ms * 1e6) as u64);
    }
    let tty = io::stdout().is_terminal() && !opts.plain;
    let file = open_wait(&opts.file).map_err(|e| format!("{}: {e}", opts.file.display()))?;
    let mut terminal = if tty { Some(ratatui::init()) } else { None };
    let result = follow(&opts, file, terminal.as_mut(), tty);
    if terminal.is_some() {
        ratatui::restore();
    }
    result
}

fn follow(
    opts: &Options,
    file: File,
    mut terminal: Option<&mut ratatui::DefaultTerminal>,
    tty: bool,
) -> Result<(), String> {
    let color = opts.color.unwrap_or(tty);
    let look = Look {
        bx: if opts.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let run_name = opts
        .file
        .canonicalize()
        .ok()
        .and_then(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| opts.file.display().to_string());
    let interval = Duration::from_secs_f64(opts.interval.max(0.05));
    let help_replay = "q quit   p pause   + faster   - slower";
    let help_live = "q quit";

    let mut reader = BufReader::new(file);
    let mut st = Tracker::new((opts.window * 1e9) as u64);
    let mut names = Names::new();
    let mut carry = String::new();
    let mut pending: Option<Event> = None;
    let mut base: Option<(u64, Instant)> = None;
    let mut speed = opts.speed.max(0.01);
    let mut paused = false;
    let mut last_draw: Option<Instant> = None;
    let mut last_event = Instant::now();
    let mut finished = false;
    let mut line = String::new();
    let mut stdout = io::stdout();

    loop {
        // ---- read events, pacing them in replay mode
        let mut eof = false;
        let deadline = Instant::now() + Duration::from_millis(25);
        loop {
            if let Some(e) = pending.take() {
                if opts.replay && st.t_serving.is_some() {
                    if paused {
                        pending = Some(e);
                        break;
                    }
                    let (bts, bwall) = *base.get_or_insert((e.ts, Instant::now()));
                    let target = bwall
                        + Duration::from_secs_f64(e.ts.saturating_sub(bts) as f64 / 1e9 / speed);
                    if target > Instant::now() {
                        pending = Some(e);
                        break;
                    }
                }
                st.feed(&e);
                if Instant::now() > deadline {
                    break;
                }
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
                continue; // the rest of the line has not been written yet
            }
            let text = std::mem::take(&mut carry);
            if let Some(e) = parse_line(&text) {
                if !names.observe(&e) {
                    last_event = Instant::now();
                    pending = Some(e);
                }
            }
        }
        let just_finished = opts.replay && eof && pending.is_none() && !finished;
        if just_finished {
            finished = true;
        }

        // ---- draw
        let status = if opts.replay {
            if finished {
                "REPLAY finished".to_string()
            } else if st.t_serving.is_none() {
                "REPLAY skipping start-up".to_string()
            } else if paused {
                format!("PAUSED x{speed}")
            } else {
                format!("REPLAY x{speed}")
            }
        } else {
            let idle = last_event.elapsed().as_secs_f64();
            if idle < 2.0 {
                "LIVE".to_string()
            } else {
                format!("LIVE, no events for {idle:.0} s")
            }
        };
        let idle = if opts.replay {
            0.0
        } else {
            last_event.elapsed().as_secs_f64()
        };
        let due = last_draw.is_none_or(|t| t.elapsed() >= interval) || just_finished;
        // Plain replay output starts when the first client connects.
        let wanted = tty || !opts.replay || st.t_serving.is_some();
        if due && wanted {
            last_draw = Some(Instant::now());
            let help = if !tty {
                None
            } else if opts.replay {
                Some(help_replay)
            } else {
                Some(help_live)
            };
            if let Some(term) = terminal.as_deref_mut() {
                term.draw(|frame| {
                    let area = frame.area();
                    let f = Frame {
                        run: &run_name,
                        status,
                        idle,
                        width: area.width,
                        height: area.height,
                        help,
                    };
                    let lines = render(&mut st, &mut names, &look, &f);
                    frame.render_widget(Paragraph::new(lines), area);
                })
                .map_err(|e| e.to_string())?;
            } else {
                let (w, h) = plain_size();
                let f = Frame {
                    run: &run_name,
                    status,
                    idle,
                    width: w,
                    height: h,
                    help,
                };
                let lines = render(&mut st, &mut names, &look, &f);
                let text = to_ansi(&lines, color) + &"-".repeat(40) + "\n";
                if stdout
                    .write_all(text.as_bytes())
                    .and_then(|_| stdout.flush())
                    .is_err()
                {
                    return Ok(()); // the reader went away
                }
            }
        }
        if finished && !tty {
            return Ok(());
        }

        // ---- keys, or a short sleep while waiting for new data
        let waiting = eof || pending.is_some() || paused || finished;
        let timeout = if waiting {
            Duration::from_millis(20)
        } else {
            Duration::ZERO
        };
        if tty {
            if term::poll(timeout).map_err(|e| e.to_string())? {
                if let TermEvent::Key(k) = term::read().map_err(|e| e.to_string())? {
                    if k.kind != KeyEventKind::Press {
                        continue;
                    }
                    let rebase = |base: &mut Option<(u64, Instant)>, now: u64| {
                        *base = Some((now, Instant::now()))
                    };
                    match k.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                            return Ok(())
                        }
                        KeyCode::Char('p') | KeyCode::Char(' ') if opts.replay => {
                            paused = !paused;
                            rebase(&mut base, st.now);
                            last_draw = None;
                        }
                        KeyCode::Char('+') | KeyCode::Char('=') if opts.replay => {
                            speed = (speed * 2.0).min(64.0);
                            rebase(&mut base, st.now);
                            last_draw = None;
                        }
                        KeyCode::Char('-') | KeyCode::Char('_') if opts.replay => {
                            speed = (speed / 2.0).max(1.0 / 64.0);
                            rebase(&mut base, st.now);
                            last_draw = None;
                        }
                        _ => {}
                    }
                }
            }
        } else if waiting {
            std::thread::sleep(timeout);
        }
    }
}

/// Frames at fixed steps of trace time, as the live view would have shown
/// them at those moments, from 3 s before the first client connects. Used to
/// record demos that line up with other logs written with CLOCK_MONOTONIC
/// times.
fn frames(opts: &Options, step: u64) -> Result<(), String> {
    let open = || File::open(&opts.file).map_err(|e| format!("{}: {e}", opts.file.display()));
    // First pass: when does serving start?
    let mut probe = Tracker::new(1);
    let mut names = Names::new();
    for line in BufReader::new(open()?).lines() {
        let Some(e) = parse_line(&line.map_err(|e| e.to_string())?) else {
            continue;
        };
        if !names.observe(&e) {
            probe.feed(&e);
            if probe.t_serving.is_some() {
                break;
            }
        }
    }
    let Some(t_serving) = probe.t_serving else {
        return Err("no client connected in this trace".into());
    };
    let begin = t_serving.saturating_sub(3_000_000_000);
    let file = open()?;
    let look = Look {
        bx: if opts.unicode { BOX_UNICODE } else { BOX_ASCII },
    };
    let color = opts.color.unwrap_or(false);
    let run_name = opts
        .file
        .canonicalize()
        .ok()
        .and_then(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| opts.file.display().to_string());
    let (w, h) = plain_size();
    let mut st = Tracker::new((opts.window * 1e9) as u64);
    let mut names = Names::new();
    let mut next: Option<u64> = None;
    let mut last_ts = 0u64;
    let mut out = io::BufWriter::new(io::stdout());

    let mut emit =
        |st: &mut Tracker, names: &mut Names, t: u64, last_ts: u64| -> Result<(), String> {
            st.now = st.now.max(t);
            let idle = t.saturating_sub(last_ts) as f64 / 1e9;
            let status = if idle < 2.0 {
                "LIVE".to_string()
            } else {
                format!("LIVE, no events for {idle:.0} s")
            };
            let f = Frame {
                run: &run_name,
                status,
                idle,
                width: w,
                height: h,
                help: None,
            };
            let lines = render(st, names, &look, &f);
            let text = format!("@frame {t}\n{}", to_ansi(&lines, color));
            out.write_all(text.as_bytes()).map_err(|e| e.to_string())
        };

    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        let Some(e) = parse_line(&line) else { continue };
        if names.observe(&e) {
            continue;
        }
        if e.ts >= begin {
            let t = next.get_or_insert(begin);
            while e.ts > *t {
                emit(&mut st, &mut names, *t, last_ts)?;
                *t += step;
            }
        }
        st.feed(&e);
        last_ts = e.ts;
    }
    if let Some(t) = next {
        emit(&mut st, &mut names, t, last_ts)?;
    }
    out.flush().map_err(|e| e.to_string())
}

fn plain_size() -> (u16, u16) {
    let get = |k: &str, d: u16| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    (get("COLUMNS", 110), get("LINES", 45))
}
