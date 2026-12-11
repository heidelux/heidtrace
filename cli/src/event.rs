//! host-events records and kernel names.
//!
//! The probe prints one CSV line per event:
//! `ts_ns,pid,tid,event,flags,a0,a1,a2,a3,str` (see docs/events.md).

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Launch,
    LaunchEx,
    GraphLaunch,
    StreamSyncEnter,
    StreamSyncExit,
    EventSyncEnter,
    EventSyncExit,
    CtxSyncEnter,
    CtxSyncExit,
    EventRecord,
    MemcpyHtod,
    MemcpyDtoh,
    MemcpyAsync,
    FuncName,
    KernelName,
    KernelFunc,
    Accept,
    Peer,
    Send,
    Close,
}

impl Kind {
    pub fn from_name(s: &str) -> Option<Kind> {
        Some(match s {
            "launch" => Kind::Launch,
            "launch_ex" => Kind::LaunchEx,
            "graph_launch" => Kind::GraphLaunch,
            "stream_sync_enter" => Kind::StreamSyncEnter,
            "stream_sync_exit" => Kind::StreamSyncExit,
            "event_sync_enter" => Kind::EventSyncEnter,
            "event_sync_exit" => Kind::EventSyncExit,
            "ctx_sync_enter" => Kind::CtxSyncEnter,
            "ctx_sync_exit" => Kind::CtxSyncExit,
            "event_record" => Kind::EventRecord,
            "memcpy_htod" => Kind::MemcpyHtod,
            "memcpy_dtoh" => Kind::MemcpyDtoh,
            "memcpy_async" => Kind::MemcpyAsync,
            "func_name" => Kind::FuncName,
            "kernel_name" => Kind::KernelName,
            "kernel_func" => Kind::KernelFunc,
            "accept" => Kind::Accept,
            "peer" => Kind::Peer,
            "send" => Kind::Send,
            "close" => Kind::Close,
            _ => return None,
        })
    }

    /// A kernel launch outside a CUDA graph.
    pub fn is_launch(self) -> bool {
        matches!(self, Kind::Launch | Kind::LaunchEx)
    }

    /// The engine waits on these after copying the sampled tokens to the host.
    pub fn is_sync_enter(self) -> bool {
        matches!(self, Kind::StreamSyncEnter | Kind::EventSyncEnter)
    }

    pub fn is_sync_exit(self) -> bool {
        matches!(self, Kind::StreamSyncExit | Kind::EventSyncExit)
    }

    pub fn is_name(self) -> bool {
        matches!(self, Kind::FuncName | Kind::KernelName | Kind::KernelFunc)
    }

    pub fn is_conn(self) -> bool {
        matches!(self, Kind::Accept | Kind::Peer | Kind::Send | Kind::Close)
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub ts: u64,
    pub pid: u32,
    pub kind: Kind,
    pub a: [u64; 4],
    pub name: String,
}

/// Parse one line of probe output. The header and broken lines give None.
pub fn parse_line(line: &str) -> Option<Event> {
    let line = line.trim_end_matches(['\n', '\r']);
    let mut f = line.splitn(10, ',');
    let ts = f.next()?.parse().ok()?;
    let pid = f.next()?.parse().ok()?;
    let _tid = f.next()?;
    let kind = Kind::from_name(f.next()?)?;
    let _flags = f.next()?;
    let mut a = [0u64; 4];
    for x in a.iter_mut() {
        *x = u64::from_str_radix(f.next()?.trim_start_matches("0x"), 16).ok()?;
    }
    let name = f.next().unwrap_or("").to_string();
    Some(Event {
        ts,
        pid,
        kind,
        a,
        name,
    })
}

/// Kernel names by function handle, in a short readable form.
pub struct Names {
    raw: HashMap<u64, String>,
    kernel: HashMap<u64, String>,
    short: HashMap<String, String>,
    cxxfilt: bool,
}

impl Names {
    pub fn new() -> Self {
        let cxxfilt = Command::new("c++filt")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        Names {
            raw: HashMap::new(),
            kernel: HashMap::new(),
            short: HashMap::new(),
            cxxfilt,
        }
    }

    /// Record a name event. Returns false for other events.
    pub fn observe(&mut self, e: &Event) -> bool {
        match e.kind {
            Kind::FuncName => {
                self.raw.insert(e.a[0], e.name.clone());
            }
            Kind::KernelName => {
                // A CUkernel handle can also be passed where a CUfunction is expected.
                self.kernel.insert(e.a[0], e.name.clone());
                self.raw.insert(e.a[0], e.name.clone());
            }
            Kind::KernelFunc => {
                if let Some(n) = self.kernel.get(&e.a[0]).cloned() {
                    self.raw.insert(e.a[1], n);
                }
            }
            _ => return false,
        }
        true
    }

    pub fn known(&self, handle: u64) -> bool {
        self.raw.contains_key(&handle)
    }

    /// Short names for the given handles, demangling new names in one batch.
    pub fn resolve(&mut self, handles: &[u64]) -> Vec<String> {
        let mut todo: Vec<String> = Vec::new();
        for h in handles {
            if let Some(m) = self.raw.get(h) {
                if !self.short.contains_key(m) && !todo.contains(m) {
                    todo.push(m.clone());
                }
            }
        }
        if !todo.is_empty() {
            let demangled = if self.cxxfilt { cxxfilt(&todo) } else { None };
            for (i, mangled) in todo.iter().enumerate() {
                let full = demangled
                    .as_ref()
                    .map(|d| d[i].clone())
                    .unwrap_or_else(|| mangled.clone());
                // The probe keeps 64 bytes of a name, so long names arrive cut
                // off and c++filt returns them unchanged.
                let short = if &full != mangled {
                    shorten(&full)
                } else {
                    read_mangled(mangled)
                };
                self.short.insert(mangled.clone(), short);
            }
        }
        handles
            .iter()
            .map(|h| match self.raw.get(h) {
                Some(m) => self.short.get(m).cloned().unwrap_or_else(|| m.clone()),
                None => format!("? {h:#x}"),
            })
            .collect()
    }
}

fn cxxfilt(names: &[String]) -> Option<Vec<String>> {
    let mut child = Command::new("c++filt")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        stdin.write_all((names.join("\n") + "\n").as_bytes()).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(String::from)
        .collect();
    (lines.len() == names.len()).then_some(lines)
}

/// Drop the return type and the parameter list of a demangled name.
pub fn shorten(name: &str) -> String {
    let name = name.strip_prefix("void ").unwrap_or(name);
    let mut depth = 0i32;
    for (i, c) in name.char_indices().rev() {
        match c {
            ')' => depth += 1,
            '(' => {
                depth -= 1;
                if depth == 0 {
                    return name[..i].to_string();
                }
            }
            _ => {}
        }
    }
    name.to_string()
}

const SKIP_HINTS: [&str; 11] = [
    "at",
    "c10",
    "native",
    "vllm",
    "std",
    "detail",
    "cuda",
    "Half",
    "BFloat16",
    "enable",
    "enable_if",
];

fn read_number(b: &[u8], pos: usize) -> Option<(usize, usize)> {
    let mut end = pos;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    if end == pos {
        return None;
    }
    let n = std::str::from_utf8(&b[pos..end]).ok()?.parse().ok()?;
    Some((n, end))
}

/// Readable form of a (possibly cut off) Itanium mangled name.
///
/// `_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_11FillFunc` becomes
/// `at::native::vectorized_elementwise_kernel [FillFunc]`.
pub fn read_mangled(name: &str) -> String {
    if !name.starts_with("_Z") || !name.is_ascii() {
        return name.to_string();
    }
    let b = name.as_bytes();
    let nested = name.starts_with("_ZN");
    let mut pos = if nested { 3 } else { 2 };
    let mut parts: Vec<&str> = Vec::new();
    while pos < b.len() {
        let Some((n, start)) = read_number(b, pos) else {
            break;
        };
        let end = start.saturating_add(n).min(b.len());
        parts.push(&name[start..end]);
        pos = start.saturating_add(n);
        if !nested {
            break;
        }
    }
    if parts.is_empty() {
        return name.to_string();
    }

    // Names inside the template arguments, such as the functor of an
    // elementwise kernel, tell kernels with the same base name apart.
    let rest = if pos < b.len() { &name[pos..] } else { "" };
    let rb = rest.as_bytes();
    let mut hints: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < rb.len() {
        if !rb[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < rb.len() && rb[i].is_ascii_digit() {
            i += 1;
        }
        let before = &rb[..start];
        let literal = before.len() >= 2
            && before[before.len() - 2] == b'L'
            && before[before.len() - 1].is_ascii_lowercase();
        let back_ref = matches!(before.last(), Some(b'S') | Some(b'T'));
        if literal || back_ref {
            continue; // a literal (Li128E) or a back reference (S0_, T1_)
        }
        let n: usize = rest[start..i].parse().unwrap_or(0);
        let end = i.saturating_add(n).min(rb.len());
        let word = &rest[i..end];
        let valid = !word.is_empty()
            && (word.as_bytes()[0].is_ascii_alphabetic() || word.as_bytes()[0] == b'_')
            && word.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_');
        if !valid {
            continue;
        }
        i = end; // do not look for names inside this one
        if word.len() > 3 && !SKIP_HINTS.contains(&word) && !hints.contains(&word) {
            hints.push(word);
        }
    }
    let base = parts.join("::");
    if hints.is_empty() {
        base
    } else {
        format!(
            "{base} [{}]",
            hints.iter().take(2).copied().collect::<Vec<_>>().join(", ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_line() {
        let e =
            parse_line("212678625952638,3578078,3578078,peer,0,0x5a1be6528230,0x9f10,0x2,0x0,\n")
                .unwrap();
        assert_eq!(e.kind, Kind::Peer);
        assert_eq!(e.a[1], 0x9f10);
        assert!(parse_line("ts_ns,pid,tid,event,flags,a0,a1,a2,a3,str").is_none());
    }

    #[test]
    fn reads_cut_off_names() {
        let cases = [
            (
                "_ZN2at6native29vectorized_elementwise_kernelILi2ENS0_11FillFunc",
                "at::native::vectorized_elementwise_kernel [FillFunc]",
            ),
            (
                "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS",
                "at::native::_scatter_gather_elementwise_kernel",
            ),
            (
                "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy",
                "at::native::unrolled_elementwise_kernel [direct_copy]",
            ),
            (
                "_ZN4vllm33apply_repetition_penalties_kernelIfEEvPT_PKbS4_PKS1_i",
                "vllm::apply_repetition_penalties_kernel",
            ),
            (
                "_Z17gemv2T_kernel_valIii6__halfS0_S0_fLi128ELi16ELi4ELi4ELb0ELb",
                "gemv2T_kernel_val [__half]",
            ),
            (
                "_ZN4vllm25fused_add_rms_norm_kernelIN3c104HalfELi8EEENSt9enable",
                "vllm::fused_add_rms_norm_kernel",
            ),
            ("kernel_unified_attention_2d", "kernel_unified_attention_2d"),
        ];
        for (input, want) in cases {
            assert_eq!(read_mangled(input), want, "{input}");
        }
    }

    #[test]
    fn shortens_demangled_names() {
        assert_eq!(
            shorten("void at::native::foo<float>(int, float*)"),
            "at::native::foo<float>"
        );
    }
}
