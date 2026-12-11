//! `heidtrace chat`: send prompts to a running vLLM server and print the
//! answer as it streams in.
//!
//! Each prompt goes over its own connection. After the answer the client
//! prints its local port, which `heidtrace top` shows in the CONNECTIONS
//! table, so a prompt can be followed from the client to the engine steps.
//! `--log` writes every prompt and chunk with its CLOCK_MONOTONIC time, the
//! clock of the probe timestamps.

use std::fs::File;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;

use crate::json::quote;
use crate::session::{now, stream_request, Record};

pub struct Options {
    pub port: u16,
    pub model: String,
    pub max_tokens: u32,
    pub pause: f64,
    pub log: Option<PathBuf>,
    pub prompts: Vec<String>,
    pub color: Option<bool>,
}

struct Paint {
    on: bool,
}

impl Paint {
    fn wrap(&self, code: &str, text: &str) -> String {
        if self.on {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
}

/// A short name for the answer prompt: "Qwen/Qwen2.5-1.5B-Instruct" gives
/// "qwen2.5".
fn short_name(model: &str) -> String {
    let base = model.rsplit('/').next().unwrap_or(model);
    let name = base.split('-').next().unwrap_or(base).to_lowercase();
    if name.is_empty() {
        "model".into()
    } else {
        name
    }
}

pub fn run(o: Options) -> Result<(), String> {
    let label = format!("{}>", short_name(&o.model));
    let indent = " ".repeat(label.chars().count() + 1);
    let interactive = o.prompts.is_empty();
    let paint = Paint {
        on: o.color.unwrap_or_else(|| io::stdout().is_terminal()),
    };
    let mut log = match &o.log {
        Some(p) => Some(File::create(p).map_err(|e| format!("{}: {e}", p.display()))?),
        None => None,
    };
    let mut out = io::stdout();
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut failed = 0;
    let mut index = 0;

    println!(
        "{}",
        paint.wrap(
            "2",
            &format!(
                "heidtrace chat -> {} on 127.0.0.1:{}, {} tokens max",
                o.model, o.port, o.max_tokens
            )
        )
    );
    loop {
        let prompt = if interactive {
            print!("\n{} ", paint.wrap("1;36", "you>"));
            let _ = out.flush();
            match lines.next() {
                Some(Ok(l)) if l.trim().is_empty() => continue,
                Some(Ok(l)) => l.trim().to_string(),
                _ => break,
            }
        } else {
            let Some(p) = o.prompts.get(index) else { break };
            index += 1;
            if o.pause > 0.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(o.pause));
            }
            println!("\n{} {p}", paint.wrap("1;36", "you>"));
            p.clone()
        };

        let id = format!("c{index}");
        let mut rec = Record::new(id.clone(), o.max_tokens);
        let mut log_line = |kind: &str, t: u64, text: &str| {
            if let Some(f) = log.as_mut() {
                let _ = writeln!(
                    f,
                    "{{\"t\": {t}, \"id\": {}, \"kind\": \"{kind}\", \"text\": {}}}",
                    quote(&id),
                    quote(text)
                );
            }
        };
        log_line("prompt", rec.t_start_ns, &prompt);
        print!("{} ", paint.wrap("1;32", &label));
        let _ = out.flush();
        let result = stream_request(&mut rec, o.port, &o.model, &prompt, &mut |t, text| {
            print!("{text}");
            let _ = io::stdout().flush();
            log_line("chunk", t, text);
        });
        println!();
        let t_end = now();
        let summary = match result {
            Ok(()) => {
                let tokens = rec.completion_tokens.unwrap_or(rec.chunks_ns.len() as i64);
                let first = rec
                    .chunks_ns
                    .first()
                    .map(|t| (t - rec.t_start_ns) as f64 / 1e6);
                let per = match (rec.chunks_ns.first(), rec.chunks_ns.last()) {
                    (Some(a), Some(b)) if tokens > 1 => {
                        Some((b - a) as f64 / 1e6 / (tokens - 1) as f64)
                    }
                    _ => None,
                };
                format!(
                    "{tokens} tokens | first token {} ms | {} ms/token | port {}",
                    first
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "-".into()),
                    per.map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".into()),
                    rec.local_port
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "-".into())
                )
            }
            Err(e) => {
                failed += 1;
                format!("error: {e}")
            }
        };
        println!("{}", paint.wrap("2", &format!("{indent}[{summary}]")));
        log_line("done", t_end, &summary);
    }
    if failed > 0 {
        return Err(format!("{failed} prompts failed"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn short_names() {
        assert_eq!(super::short_name("Qwen/Qwen2.5-1.5B-Instruct"), "qwen2.5");
        assert_eq!(super::short_name("meta-llama/Llama-3.1-8B"), "llama");
        assert_eq!(super::short_name("gpt2"), "gpt2");
    }
}
