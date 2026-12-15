//! The small part of TOML that the GPU profiles use, without extra crates:
//! comments, `[section]` and `[a.b]` headers, and `key = value` with strings,
//! integers, floats, booleans, and arrays of those (arrays may span lines).
//! Inline tables, dates, and multi-line strings are not supported and give an
//! error naming the line.

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<Val>),
}

impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Val::Str(s) => write!(f, "{}", quote(s)),
            Val::Int(i) => write!(f, "{i}"),
            Val::Float(x) => {
                if x.fract() == 0.0 && x.abs() < 1e15 {
                    write!(f, "{x:.1}")
                } else {
                    write!(f, "{x}")
                }
            }
            Val::Bool(b) => write!(f, "{b}"),
            Val::Array(a) => {
                let items: Vec<String> = a.iter().map(Val::to_string).collect();
                write!(f, "[{}]", items.join(", "))
            }
        }
    }
}

impl Val {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Val::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Val::Float(x) => Some(*x),
            Val::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_strs(&self) -> Option<Vec<String>> {
        match self {
            Val::Array(a) => a.iter().map(|v| v.as_str().map(str::to_string)).collect(),
            _ => None,
        }
    }
}

pub fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A parsed document: `(section.key, value)` pairs in file order. Keys before
/// the first header have no section prefix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Doc {
    pub entries: Vec<(String, Val)>,
}

impl Doc {
    pub fn get(&self, key: &str) -> Option<&Val> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Set a key, keeping its place if it exists.
    pub fn set(&mut self, key: &str, v: Val) {
        match self.entries.iter_mut().find(|(k, _)| k == key) {
            Some(e) => e.1 = v,
            None => self.entries.push((key.to_string(), v)),
        }
    }

    /// Write the document back as TOML, grouped by section.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let mut section: Option<&str> = None;
        for (k, v) in &self.entries {
            let (sec, key) = match k.rsplit_once('.') {
                Some((s, key)) => (s, key),
                None => ("", k.as_str()),
            };
            if section != Some(sec) {
                if !sec.is_empty() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&format!("[{sec}]\n"));
                }
                section = Some(sec);
            }
            out.push_str(&format!("{key} = {v}\n"));
        }
        out
    }
}

/// Remove a comment that is not inside a string.
fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut prev_backslash = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' if !(in_str && prev_backslash) => in_str = !in_str,
            '#' if !in_str => return &line[..i],
            _ => {}
        }
        prev_backslash = c == '\\' && !prev_backslash;
    }
    line
}

fn is_bare_key(k: &str) -> bool {
    !k.is_empty()
        && k.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

struct Cursor<'a> {
    s: &'a [u8],
    i: usize,
}

impl Cursor<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn value(&mut self) -> Result<Val, String> {
        self.ws();
        match self.s.get(self.i) {
            None => Err("missing value".into()),
            Some(b'"') => self.string().map(Val::Str),
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Val::Array(items));
                    }
                    items.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {}
                        _ => return Err("expected , or ] in array".into()),
                    }
                }
            }
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len()
                    && !matches!(self.s[self.i], b',' | b']' | b' ' | b'\t' | b'\n' | b'\r')
                {
                    self.i += 1;
                }
                let word =
                    std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
                let plain = word.replace('_', "");
                match word {
                    "true" => Ok(Val::Bool(true)),
                    "false" => Ok(Val::Bool(false)),
                    _ => plain
                        .parse::<i64>()
                        .map(Val::Int)
                        .or_else(|_| plain.parse::<f64>().map(Val::Float))
                        .map_err(|_| format!("unsupported value {word:?}")),
                }
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        let text = std::str::from_utf8(&self.s[self.i..]).map_err(|e| e.to_string())?;
        let mut chars = text.char_indices();
        while let Some((j, c)) = chars.next() {
            match c {
                '"' => {
                    self.i += j + 1;
                    return Ok(out);
                }
                '\\' => match chars.next().map(|(_, e)| e) {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    other => return Err(format!("unsupported escape \\{}", other.unwrap_or(' '))),
                },
                '\n' => return Err("string not closed on its line".into()),
                c => out.push(c),
            }
        }
        Err("string not closed".into())
    }
}

pub fn parse(text: &str) -> Result<Doc, String> {
    let mut doc = Doc::default();
    let mut section = String::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut n = 0;
    while n < lines.len() {
        let lineno = n + 1;
        let mut line = strip_comment(lines[n]).trim().to_string();
        n += 1;
        if line.is_empty() {
            continue;
        }
        if let Some(h) = line.strip_prefix('[') {
            let name = h
                .strip_suffix(']')
                .ok_or(format!("line {lineno}: header not closed"))?
                .trim();
            if name.starts_with('[') || !name.split('.').all(is_bare_key) {
                return Err(format!("line {lineno}: unsupported header [{name}]"));
            }
            section = name.to_string();
            continue;
        }
        let Some((k, _)) = line.split_once('=') else {
            return Err(format!("line {lineno}: expected key = value"));
        };
        let key = k.trim().to_string();
        if !is_bare_key(&key) {
            return Err(format!("line {lineno}: unsupported key {key:?}"));
        }
        // An array may continue on the next lines until its brackets close.
        let depth = |s: &str| {
            let mut d = 0i32;
            let mut in_str = false;
            for c in s.chars() {
                match c {
                    '"' => in_str = !in_str,
                    '[' if !in_str => d += 1,
                    ']' if !in_str => d -= 1,
                    _ => {}
                }
            }
            d
        };
        while depth(&line) > 0 && n < lines.len() {
            line.push('\n');
            line.push_str(strip_comment(lines[n]).trim());
            n += 1;
        }
        let rest = &line[line.find('=').unwrap() + 1..];
        let mut cur = Cursor {
            s: rest.as_bytes(),
            i: 0,
        };
        let v = cur.value().map_err(|e| format!("line {lineno}: {e}"))?;
        cur.ws();
        if cur.i != cur.s.len() {
            return Err(format!("line {lineno}: unexpected text after the value"));
        }
        let full = if section.is_empty() {
            key
        } else {
            format!("{section}.{key}")
        };
        if doc.get(&full).is_some() {
            return Err(format!("line {lineno}: {full} is set twice"));
        }
        doc.entries.push((full, v));
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_subset() {
        let d = parse(
            r#"
            extends = "baseline"   # a comment
            [server]
            model = "Qwen/Qwen2.5-7B-Instruct"
            port = 18_010
            util = 0.8
            eager = false
            args = ["--max-num-seqs", "64",
                    "--seed", "0"]   # spans lines
            [device_probes.limits]
            note = "a # inside a string"
            "#,
        )
        .unwrap();
        assert_eq!(d.get("extends"), Some(&Val::Str("baseline".into())));
        assert_eq!(d.get("server.port"), Some(&Val::Int(18010)));
        assert_eq!(d.get("server.util"), Some(&Val::Float(0.8)));
        assert_eq!(d.get("server.eager"), Some(&Val::Bool(false)));
        assert_eq!(
            d.get("server.args").unwrap().as_strs().unwrap(),
            ["--max-num-seqs", "64", "--seed", "0"]
        );
        assert_eq!(
            d.get("device_probes.limits.note").unwrap().as_str(),
            Some("a # inside a string")
        );
    }

    #[test]
    fn round_trips() {
        let text = "extends = \"baseline\"\n\n[gpu]\nname = \"Tesla T4\"\nsms = 40\n\n[server]\nargs = [\"a\", \"b\"]\n";
        let d = parse(text).unwrap();
        assert_eq!(d.render(), text);
        assert_eq!(parse(&d.render()).unwrap(), d);
    }

    #[test]
    fn errors_name_the_line() {
        assert!(parse("[a]\nx = 1\nx = 2").unwrap_err().contains("line 3"));
        assert!(parse("x = {a = 1}").unwrap_err().contains("line 1"));
        assert!(parse("x = \"open").unwrap_err().contains("line 1"));
    }
}
