//! Shared pieces of the terminal views: framed ASCII or Unicode tables,
//! section titles, number formatting, and plain ANSI output for terminals
//! that are not interactive (pipes, recordings, issue reports).

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

// ------------------------------------------------------------------ tables --

pub const BOX_ASCII: [&str; 11] = ["+", "+", "+", "+", "+", "+", "+", "+", "+", "-", "|"];
pub const BOX_UNICODE: [&str; 11] = ["┌", "┬", "┐", "├", "┼", "┤", "└", "┴", "┘", "─", "│"];

pub struct Cell {
    pub text: String,
    pub style: Style,
}

pub fn c(text: impl ToString) -> Cell {
    Cell {
        text: text.to_string(),
        style: Style::new(),
    }
}

pub fn cs(text: impl ToString, style: Style) -> Cell {
    Cell {
        text: text.to_string(),
        style,
    }
}

pub struct Look {
    pub bx: [&'static str; 11],
}

impl Look {
    pub fn title(&self, name: &str, detail: &str) -> Line<'static> {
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
    pub fn grid(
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

pub fn pct(values: &[f64], p: f64) -> Option<f64> {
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

pub fn avg(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / n as f64)
}

pub fn fmt(v: Option<f64>, digits: usize) -> String {
    v.map(|x| format!("{x:.digits$}"))
        .unwrap_or_else(|| "-".into())
}

pub fn thousands(n: u64) -> String {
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

pub fn to_ansi(lines: &[Line], color: bool) -> String {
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

pub fn plain_size() -> (u16, u16) {
    let get = |k: &str, d: u16| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    (get("COLUMNS", 110), get("LINES", 45))
}
