//! Read the CUDA fat binaries inside a shared library without the CUDA
//! toolkit.
//!
//! A library with GPU code carries it in an ELF section named `.nv_fatbin`.
//! The section holds one or more fat binaries, and each fat binary holds
//! entries: machine code (SASS, a cubin ELF) for one GPU architecture, or PTX
//! text for one virtual architecture. Entries are often LZ4-compressed.
//!
//! Device probes need PTX: bpftime patches the eBPF program into the PTX of a
//! kernel and compiles the result for the GPU. A kernel can therefore be
//! probed on a GPU only if the library ships PTX for an architecture at or
//! below the GPU's. That is what `heidtrace kernel-map` reports.
//!
//! The layout follows `fatbinary_section.h` from the CUDA toolkit and what
//! `cuobjdump` prints; fields this code does not need are skipped.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const FLAG_COMPRESSED: u64 = 0x2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ptx,
    Sass,
    Other(u16),
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub kind: Kind,
    /// Architecture number: 75 for sm_75 or compute_75.
    pub arch: u32,
    pub compressed: bool,
    /// File offset and length of the payload as stored.
    pub offset: u64,
    pub stored: u64,
    pub size: u64,
}

impl Entry {
    #[cfg(test)]
    pub fn label(&self) -> String {
        match self.kind {
            Kind::Ptx => format!("compute_{}", self.arch),
            Kind::Sass => format!("sm_{}", self.arch),
            Kind::Other(k) => format!("kind{k}_{}", self.arch),
        }
    }
}

// ------------------------------------------------------------------- ELF --

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub kind: u32,
    pub offset: u64,
    pub size: u64,
}

/// The section headers of a 64-bit little-endian ELF file, read through
/// `read_at`. Returns `None` for anything else.
pub fn sections(read_at: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Option<Vec<Section>> {
    let h = read_at(0, 64)?;
    if &h[0..4] != b"\x7fELF" || h[4] != 2 || h[5] != 1 {
        return None;
    }
    let shoff = u64_at(&h, 0x28);
    let shentsize = u16_at(&h, 0x3a) as u64;
    let mut shnum = u16_at(&h, 0x3c) as u64;
    let mut shstrndx = u16_at(&h, 0x3e) as u64;
    if shoff == 0 || shentsize < 64 {
        return None;
    }
    if shnum == 0 || shstrndx == 0xffff {
        // Extended numbering: the real values live in section 0.
        let s0 = read_at(shoff, 64)?;
        if shnum == 0 {
            shnum = u64_at(&s0, 32);
        }
        if shstrndx == 0xffff {
            shstrndx = u32_at(&s0, 40) as u64;
        }
    }
    if shnum > 1 << 20 {
        return None;
    }
    let table = read_at(shoff, (shnum * shentsize) as usize)?;
    let raw: Vec<(u32, Section)> = (0..shnum as usize)
        .map(|i| {
            let s = &table[i * shentsize as usize..];
            (
                u32_at(s, 0),
                Section {
                    name: String::new(),
                    kind: u32_at(s, 4),
                    offset: u64_at(s, 24),
                    size: u64_at(s, 32),
                },
            )
        })
        .collect();
    let strtab = raw.get(shstrndx as usize).map(|(_, s)| s.clone())?;
    let names = read_at(strtab.offset, strtab.size.min(1 << 24) as usize)?;
    Some(
        raw.into_iter()
            .map(|(n, mut s)| {
                s.name = c_str(&names, n as usize);
                s
            })
            .collect(),
    )
}

fn c_str(b: &[u8], at: usize) -> String {
    if at >= b.len() {
        return String::new();
    }
    let end = b[at..]
        .iter()
        .position(|&c| c == 0)
        .map_or(b.len(), |e| at + e);
    String::from_utf8_lossy(&b[at..end]).into_owned()
}

/// Names of the GPU kernels in a cubin: global functions that have a
/// `.text.<name>` section.
pub fn cubin_kernels(cubin: &[u8]) -> Vec<String> {
    let read = |o: u64, n: usize| {
        let o = o as usize;
        cubin.get(o..o.checked_add(n)?).map(<[u8]>::to_vec)
    };
    let Some(secs) = sections(&read) else {
        return Vec::new();
    };
    let mut out: Vec<String> = secs
        .iter()
        .filter_map(|s| s.name.strip_prefix(".text."))
        .map(str::to_string)
        .collect();
    out.sort();
    out.dedup();
    out
}

// ------------------------------------------------------------------- LZ4 --

/// Decompress one LZ4 block (no frame header) of known output size.
pub fn lz4_block(src: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(size);
    let mut i = 0;
    let more = |i: &mut usize, mut n: usize| -> Option<usize> {
        loop {
            let b = *src.get(*i)?;
            *i += 1;
            n += b as usize;
            if b != 255 {
                return Some(n);
            }
        }
    };
    while i < src.len() {
        let token = src[i];
        i += 1;
        let mut lit = (token >> 4) as usize;
        if lit == 15 {
            lit = more(&mut i, lit)?;
        }
        out.extend_from_slice(src.get(i..i.checked_add(lit)?)?);
        i += lit;
        if i >= src.len() || out.len() >= size {
            break; // the last sequence has literals only
        }
        let off = u16::from_le_bytes([*src.get(i)?, *src.get(i + 1)?]) as usize;
        i += 2;
        if off == 0 || off > out.len() {
            return None;
        }
        let mut m = (token & 15) as usize;
        if m == 15 {
            m = more(&mut i, m)?;
        }
        m += 4;
        let start = out.len() - off;
        for k in 0..m {
            let b = out[start + k];
            out.push(b);
        }
    }
    out.truncate(size);
    Some(out)
}

// ---------------------------------------------------------------- reader --

pub struct Lib {
    file: File,
    pub size: u64,
    pub entries: Vec<Entry>,
}

impl Lib {
    /// Open a file and list its fatbin entries. `Ok(None)` means the file is
    /// not an ELF file or has no GPU code.
    pub fn open(path: &Path) -> Result<Option<Lib>, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let size = file.metadata().map(|m| m.len()).unwrap_or(0);
        let read_at = |o: u64, n: usize| -> Option<Vec<u8>> {
            if o.checked_add(n as u64)? > size {
                return None;
            }
            let mut buf = vec![0u8; n];
            file.read_exact_at(&mut buf, o).ok()?;
            Some(buf)
        };
        let Some(secs) = sections(&read_at) else {
            return Ok(None);
        };
        let mut entries = Vec::new();
        for s in secs
            .iter()
            .filter(|s| s.name == ".nv_fatbin" || s.name == "__nv_relfatbin")
        {
            if s.kind == 8 {
                continue; // SHT_NOBITS
            }
            entries.extend(walk(&read_at, s.offset, s.size));
        }
        if entries.is_empty() {
            return Ok(None);
        }
        Ok(Some(Lib {
            file,
            size,
            entries,
        }))
    }

    /// The payload of an entry, decompressed.
    pub fn payload(&self, e: &Entry) -> Option<Vec<u8>> {
        let mut buf = vec![0u8; e.stored as usize];
        self.file.read_exact_at(&mut buf, e.offset).ok()?;
        if e.compressed {
            lz4_block(&buf, e.size as usize)
        } else {
            Some(buf)
        }
    }
}

/// List the entries of the fat binaries in `[start, start + len)`.
pub fn walk(read_at: &dyn Fn(u64, usize) -> Option<Vec<u8>>, start: u64, len: u64) -> Vec<Entry> {
    let mut out = Vec::new();
    let end = start + len;
    let mut pos = start;
    while pos + 16 <= end {
        let Some(h) = read_at(pos, 16) else { break };
        if u32_at(&h, 0) != FATBIN_MAGIC {
            pos += 8; // fat binaries are 8-byte aligned; skip padding
            continue;
        }
        let hsize = u16_at(&h, 6) as u64;
        let fsize = u64_at(&h, 8);
        let body_end = (pos + hsize + fsize).min(end);
        let mut e = pos + hsize;
        while e + 64 <= body_end {
            let Some(eh) = read_at(e, 64) else { break };
            let kind = u16_at(&eh, 0);
            let ehsize = u32_at(&eh, 4) as u64;
            let psize = u64_at(&eh, 8);
            if ehsize < 64 || psize == 0 && kind == 0 {
                break;
            }
            let compressed_size = u32_at(&eh, 16) as u64;
            let arch = u32_at(&eh, 28);
            let flags = u64_at(&eh, 40);
            let size = u64_at(&eh, 56);
            let compressed = flags & FLAG_COMPRESSED != 0;
            let stored = if compressed && compressed_size > 0 {
                compressed_size
            } else {
                psize
            };
            out.push(Entry {
                kind: match kind {
                    1 => Kind::Ptx,
                    2 => Kind::Sass,
                    k => Kind::Other(k),
                },
                arch,
                compressed,
                offset: e + ehsize,
                stored: stored.min(psize),
                size: if compressed && size > 0 { size } else { psize },
            });
            e += ehsize + psize;
        }
        pos = (pos + hsize + fsize).max(pos + 16);
        pos = (pos + 7) & !7;
    }
    out
}

// ------------------------------------------------------------------- PTX --

pub struct PtxInfo {
    /// `.target`, e.g. `sm_75` or `sm_90a`.
    pub target: String,
    pub kernels: Vec<String>,
}

/// The target and the kernel names (`.entry`) of a PTX module.
pub fn ptx_info(text: &str) -> PtxInfo {
    let mut target = String::new();
    let mut kernels = Vec::new();
    for line in text.lines() {
        let l = line.trim_start();
        if let Some(t) = l.strip_prefix(".target") {
            target = t
                .split([',', ' ', '\t'])
                .find(|w| !w.is_empty())
                .unwrap_or("")
                .to_string();
            continue;
        }
        let l = l.strip_prefix(".visible").unwrap_or(l).trim_start();
        let l = l.strip_prefix(".weak").unwrap_or(l).trim_start();
        if let Some(rest) = l.strip_prefix(".entry") {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && *c != '(')
                .collect();
            if !name.is_empty() {
                kernels.push(name);
            }
        }
    }
    PtxInfo { target, kernels }
}

/// Can PTX built for `target` be compiled for a GPU of architecture `gpu`?
/// PTX runs on its own architecture and every later one, except the
/// architecture-specific targets (`sm_90a`, `sm_100a`) that run only on
/// their own architecture.
pub fn ptx_runs_on(target: &str, gpu: u32) -> bool {
    let t = target
        .trim_start_matches("sm_")
        .trim_start_matches("compute_");
    let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
    let Ok(arch) = digits.parse::<u32>() else {
        return false;
    };
    let specific = t[digits.len()..].starts_with('a') || t[digits.len()..].starts_with('f');
    if specific {
        arch == gpu
    } else {
        arch <= gpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le16(v: u16) -> [u8; 2] {
        v.to_le_bytes()
    }

    /// One fat binary with the given entries (kind, arch, payload).
    fn fatbin(entries: &[(u16, u32, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (kind, arch, payload) in entries {
            // Payloads are padded to 8 bytes, as nvcc does.
            let mut payload = payload.to_vec();
            payload.resize(payload.len().div_ceil(8) * 8, 0);
            let mut h = vec![0u8; 64];
            h[0..2].copy_from_slice(&le16(*kind));
            h[2..4].copy_from_slice(&le16(0x0101));
            h[4..8].copy_from_slice(&64u32.to_le_bytes());
            h[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            h[28..32].copy_from_slice(&arch.to_le_bytes());
            h[40..48].copy_from_slice(&1u64.to_le_bytes());
            body.extend(h);
            body.extend(payload);
        }
        let mut out = Vec::new();
        out.extend(FATBIN_MAGIC.to_le_bytes());
        out.extend(le16(1));
        out.extend(le16(16));
        out.extend((body.len() as u64).to_le_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn walks_entries() {
        let ptx = b".version 8.0\n.target sm_80\n.visible .entry k1(\n)\n.entry k2 (\n)\n";
        let mut data = fatbin(&[(2, 75, b"cubin..."), (1, 80, ptx)]);
        data.extend([0u8; 8]); // padding between fat binaries
        data.extend(fatbin(&[(1, 52, b".target sm_52\n")]));
        let read = |o: u64, n: usize| data.get(o as usize..o as usize + n).map(<[u8]>::to_vec);
        let es = walk(&read, 0, data.len() as u64);
        let labels: Vec<String> = es.iter().map(Entry::label).collect();
        assert_eq!(labels, ["sm_75", "compute_80", "compute_52"]);
        let p = &es[1];
        let text = &data[p.offset as usize..(p.offset + p.stored) as usize];
        let info = ptx_info(std::str::from_utf8(text).unwrap());
        assert_eq!(info.target, "sm_80");
        assert_eq!(info.kernels, ["k1", "k2"]);
    }

    #[test]
    fn lz4() {
        // "abcabcabcabc!" : 3 literals, then a match of 9 at offset 3, then "!".
        let block = [0x35, b'a', b'b', b'c', 3, 0, 0x10, b'!'];
        assert_eq!(lz4_block(&block, 13).unwrap(), b"abcabcabcabc!");
        // A bad offset is an error, not a panic.
        assert!(lz4_block(&[0x10, b'a', 9, 0], 8).is_none());
    }

    #[test]
    fn ptx_compatibility() {
        assert!(ptx_runs_on("sm_52", 75));
        assert!(ptx_runs_on("sm_75", 75));
        assert!(!ptx_runs_on("sm_80", 75));
        assert!(!ptx_runs_on("sm_120", 75));
        assert!(ptx_runs_on("sm_90a", 90));
        assert!(!ptx_runs_on("sm_90a", 100));
        assert!(ptx_runs_on("compute_80", 90));
    }
}
