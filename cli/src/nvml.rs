//! Device counters from NVML (`libnvidia-ml.so.1`), the library behind
//! `nvidia-smi`.
//!
//! NVML sees the GPU as a whole: utilisation, memory, clocks, power,
//! temperature, PCIe traffic, and why the clocks are held down. It cannot see
//! inside a kernel, which is what the device probes are for, but it puts them
//! in context: a slow attention kernel means something else when the GPU is
//! power-capped or another process holds half of its memory.
//!
//! Every query here is read-only and works without root. Functions that an
//! older driver does not export are skipped instead of failing.

use std::ffi::{c_char, c_void};

use crate::dl::{c_buf, Lib};

type Dev = *mut c_void;
type Ret = i32;

const NVML_SUCCESS: Ret = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: Ret = 7;

const CLOCK_SM: u32 = 1;
const CLOCK_MEM: u32 = 2;
const TEMPERATURE_GPU: u32 = 0;
const PCIE_TX: u32 = 0;
const PCIE_RX: u32 = 1;

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: u32,
    memory: u32,
}

/// `nvmlProcessInfo_t` (v2 and v3 share this layout).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProcessInfo {
    pid: u32,
    used_gpu_memory: u64,
    gpu_instance_id: u32,
    compute_instance_id: u32,
}

/// `nvmlProcessInfo_v1_t`, for drivers without the v2 or v3 call.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProcessInfoV1 {
    pid: u32,
    used_gpu_memory: u64,
}

macro_rules! nvml_fns {
    (
        required { $($r:ident: fn($($ra:ty),*);)* }
        optional { $($o:ident: fn($($oa:ty),*);)* }
    ) => {
        #[allow(non_snake_case)]
        struct Fns {
            $($r: unsafe extern "C" fn($($ra),*) -> Ret,)*
            $($o: Option<unsafe extern "C" fn($($oa),*) -> Ret>,)*
        }

        impl Fns {
            fn load(lib: &Lib) -> Result<Fns, String> {
                Ok(Fns {
                    $($r: unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($ra),*) -> Ret>(
                            lib.need(stringify!($r))?,
                        )
                    },)*
                    $($o: lib.find(stringify!($o)).map(|p| unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($oa),*) -> Ret>(p)
                    }),)*
                })
            }
        }
    };
}

nvml_fns! {
    required {
        nvmlInit_v2: fn();
        nvmlDeviceGetCount_v2: fn(*mut u32);
        nvmlDeviceGetHandleByIndex_v2: fn(u32, *mut Dev);
        nvmlDeviceGetName: fn(Dev, *mut c_char, u32);
        nvmlDeviceGetMemoryInfo: fn(Dev, *mut Memory);
    }
    optional {
        nvmlSystemGetDriverVersion: fn(*mut c_char, u32);
        nvmlSystemGetCudaDriverVersion_v2: fn(*mut i32);
        nvmlDeviceGetUUID: fn(Dev, *mut c_char, u32);
        nvmlDeviceGetPciInfo_v3: fn(Dev, *mut [u8; 68]);
        nvmlDeviceGetCudaComputeCapability: fn(Dev, *mut i32, *mut i32);
        nvmlDeviceGetUtilizationRates: fn(Dev, *mut Utilization);
        nvmlDeviceGetClockInfo: fn(Dev, u32, *mut u32);
        nvmlDeviceGetMaxClockInfo: fn(Dev, u32, *mut u32);
        nvmlDeviceGetPowerUsage: fn(Dev, *mut u32);
        nvmlDeviceGetEnforcedPowerLimit: fn(Dev, *mut u32);
        nvmlDeviceGetTemperature: fn(Dev, u32, *mut u32);
        nvmlDeviceGetPcieThroughput: fn(Dev, u32, *mut u32);
        nvmlDeviceGetCurrPcieLinkGeneration: fn(Dev, *mut u32);
        nvmlDeviceGetCurrPcieLinkWidth: fn(Dev, *mut u32);
        nvmlDeviceGetPerformanceState: fn(Dev, *mut i32);
        nvmlDeviceGetCurrentClocksThrottleReasons: fn(Dev, *mut u64);
        nvmlDeviceGetNumGpuCores: fn(Dev, *mut u32);
        nvmlDeviceGetMemoryBusWidth: fn(Dev, *mut u32);
        nvmlDeviceGetComputeRunningProcesses_v3: fn(Dev, *mut u32, *mut ProcessInfo);
        nvmlDeviceGetComputeRunningProcesses_v2: fn(Dev, *mut u32, *mut ProcessInfo);
        nvmlDeviceGetComputeRunningProcesses: fn(Dev, *mut u32, *mut ProcessInfoV1);
    }
}

pub struct Nvml {
    f: Fns,
}

/// What does not change while the GPU runs.
#[derive(Clone, Debug, Default)]
pub struct Info {
    /// NVML index, the same number `nvidia-smi` shows.
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub pci_bus: String,
    /// Compute capability, e.g. (7, 5) for a Tesla T4.
    pub cc: Option<(i32, i32)>,
    pub mem_total: u64,
    pub max_sm_mhz: Option<u32>,
    pub max_mem_mhz: Option<u32>,
    pub power_limit_mw: Option<u32>,
    pub cores: Option<u32>,
    pub bus_width: Option<u32>,
    pub pcie: Option<(u32, u32)>,
}

impl Info {
    pub fn sm(&self) -> Option<String> {
        self.cc.map(|(a, b)| format!("sm_{a}{b}"))
    }

    /// Streaming multiprocessors, from the CUDA core count and the cores
    /// per SM of the architecture. NVML has no direct call for it.
    pub fn sms(&self) -> Option<u32> {
        let per_sm = match self.cc? {
            (7, _) => 64,
            (8, 0) => 64,
            (6, 0) => 64,
            (6, _) => 128,
            (5, _) => 128,
            (a, _) if a >= 8 => 128,
            _ => return None,
        };
        Some(self.cores? / per_sm)
    }
}

/// One reading of the live counters. Missing values are `None`.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// `CLOCK_MONOTONIC` time of the reading, the trace clock.
    pub ts: u64,
    pub util_gpu: Option<u32>,
    pub util_mem: Option<u32>,
    pub mem_used: u64,
    pub mem_total: u64,
    pub sm_mhz: Option<u32>,
    pub mem_mhz: Option<u32>,
    pub power_mw: Option<u32>,
    pub temp_c: Option<u32>,
    pub pcie_tx_kbs: Option<u32>,
    pub pcie_rx_kbs: Option<u32>,
    pub pstate: Option<i32>,
    pub throttle: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Proc {
    pub pid: u32,
    pub mem: Option<u64>,
}

pub struct Device<'a> {
    nvml: &'a Nvml,
    handle: Dev,
    pub info: Info,
}

fn ok(r: Ret) -> bool {
    r == NVML_SUCCESS
}

impl Nvml {
    pub fn load() -> Result<Nvml, String> {
        let lib = Lib::open("libnvidia-ml.so.1")?;
        let f = Fns::load(&lib)?;
        let r = unsafe { (f.nvmlInit_v2)() };
        if !ok(r) {
            return Err(format!("nvmlInit failed with NVML error {r}"));
        }
        Ok(Nvml { f })
    }

    pub fn driver(&self) -> Option<String> {
        let g = self.f.nvmlSystemGetDriverVersion?;
        let mut buf = [0 as c_char; 96];
        ok(unsafe { g(buf.as_mut_ptr(), buf.len() as u32) }).then(|| c_buf(&buf))
    }

    /// The CUDA version the driver supports, e.g. "13.2".
    pub fn cuda(&self) -> Option<String> {
        let g = self.f.nvmlSystemGetCudaDriverVersion_v2?;
        let mut v = 0;
        ok(unsafe { g(&mut v) }).then(|| format!("{}.{}", v / 1000, (v % 1000) / 10))
    }

    pub fn count(&self) -> u32 {
        let mut n = 0;
        if ok(unsafe { (self.f.nvmlDeviceGetCount_v2)(&mut n) }) {
            n
        } else {
            0
        }
    }

    pub fn device(&self, index: u32) -> Result<Device<'_>, String> {
        let mut h: Dev = std::ptr::null_mut();
        let r = unsafe { (self.f.nvmlDeviceGetHandleByIndex_v2)(index, &mut h) };
        if !ok(r) {
            return Err(format!("no GPU with NVML index {index} (NVML error {r})"));
        }
        Ok(self.describe(index, h))
    }

    fn by_uuid(&self, uuid: &str) -> Option<u32> {
        (0..self.count()).find(|&i| {
            self.device(i)
                .map(|d| d.info.uuid.starts_with(uuid))
                .unwrap_or(false)
        })
    }

    /// The GPUs this process may use: the ones named in
    /// `CUDA_VISIBLE_DEVICES` (numbers or `GPU-` UUIDs), or all of them.
    ///
    /// Numbers are taken as NVML indices, which follow the PCI bus order.
    /// CUDA numbers GPUs fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
    /// so on a machine with mixed GPUs set that variable to make the two
    /// orders agree.
    pub fn visible(&self) -> Vec<u32> {
        match std::env::var("CUDA_VISIBLE_DEVICES") {
            Ok(v) => parse_visible(&v)
                .into_iter()
                .filter_map(|e| match e {
                    Visible::Index(i) => (i < self.count()).then_some(i),
                    Visible::Uuid(u) => self.by_uuid(&u),
                })
                .collect(),
            Err(_) => (0..self.count()).collect(),
        }
    }

    fn describe(&self, index: u32, h: Dev) -> Device<'_> {
        let f = &self.f;
        let mut info = Info {
            index,
            ..Info::default()
        };
        let mut buf = [0 as c_char; 96];
        if ok(unsafe { (f.nvmlDeviceGetName)(h, buf.as_mut_ptr(), buf.len() as u32) }) {
            info.name = c_buf(&buf);
        }
        if let Some(g) = f.nvmlDeviceGetUUID {
            let mut buf = [0 as c_char; 96];
            if ok(unsafe { g(h, buf.as_mut_ptr(), buf.len() as u32) }) {
                info.uuid = c_buf(&buf);
            }
        }
        if let Some(g) = f.nvmlDeviceGetPciInfo_v3 {
            let mut raw = [0u8; 68];
            if ok(unsafe { g(h, &mut raw) }) {
                let id: Vec<c_char> = raw[36..68].iter().map(|&b| b as c_char).collect();
                info.pci_bus = c_buf(&id);
            }
        }
        if let Some(g) = f.nvmlDeviceGetCudaComputeCapability {
            let (mut a, mut b) = (0, 0);
            if ok(unsafe { g(h, &mut a, &mut b) }) {
                info.cc = Some((a, b));
            }
        }
        let mut m = Memory::default();
        if ok(unsafe { (f.nvmlDeviceGetMemoryInfo)(h, &mut m) }) {
            info.mem_total = m.total;
        }
        let u32_of = |g: Option<unsafe extern "C" fn(Dev, u32, *mut u32) -> Ret>, arg: u32| {
            let g = g?;
            let mut v = 0;
            ok(unsafe { g(h, arg, &mut v) }).then_some(v)
        };
        let u32_get = |g: Option<unsafe extern "C" fn(Dev, *mut u32) -> Ret>| {
            let g = g?;
            let mut v = 0;
            ok(unsafe { g(h, &mut v) }).then_some(v)
        };
        info.max_sm_mhz = u32_of(f.nvmlDeviceGetMaxClockInfo, CLOCK_SM);
        info.max_mem_mhz = u32_of(f.nvmlDeviceGetMaxClockInfo, CLOCK_MEM);
        info.power_limit_mw = u32_get(f.nvmlDeviceGetEnforcedPowerLimit);
        info.cores = u32_get(f.nvmlDeviceGetNumGpuCores);
        info.bus_width = u32_get(f.nvmlDeviceGetMemoryBusWidth);
        info.pcie = u32_get(f.nvmlDeviceGetCurrPcieLinkGeneration)
            .zip(u32_get(f.nvmlDeviceGetCurrPcieLinkWidth));
        Device {
            nvml: self,
            handle: h,
            info,
        }
    }
}

impl Device<'_> {
    /// Read every live counter once. PCIe throughput is measured by the
    /// driver over about 20 ms, so a sample takes that long.
    pub fn sample(&self, pcie: bool) -> Sample {
        let f = &self.nvml.f;
        let h = self.handle;
        let mut s = Sample {
            ts: crate::session::now(),
            mem_total: self.info.mem_total,
            ..Sample::default()
        };
        let mut m = Memory::default();
        if ok(unsafe { (f.nvmlDeviceGetMemoryInfo)(h, &mut m) }) {
            s.mem_used = m.used;
            s.mem_total = m.total;
        }
        if let Some(g) = f.nvmlDeviceGetUtilizationRates {
            let mut u = Utilization::default();
            if ok(unsafe { g(h, &mut u) }) {
                s.util_gpu = Some(u.gpu);
                s.util_mem = Some(u.memory);
            }
        }
        let u32_of = |g: Option<unsafe extern "C" fn(Dev, u32, *mut u32) -> Ret>, arg: u32| {
            let g = g?;
            let mut v = 0;
            ok(unsafe { g(h, arg, &mut v) }).then_some(v)
        };
        s.sm_mhz = u32_of(f.nvmlDeviceGetClockInfo, CLOCK_SM);
        s.mem_mhz = u32_of(f.nvmlDeviceGetClockInfo, CLOCK_MEM);
        s.temp_c = u32_of(f.nvmlDeviceGetTemperature, TEMPERATURE_GPU);
        if pcie {
            s.pcie_tx_kbs = u32_of(f.nvmlDeviceGetPcieThroughput, PCIE_TX);
            s.pcie_rx_kbs = u32_of(f.nvmlDeviceGetPcieThroughput, PCIE_RX);
        }
        if let Some(g) = f.nvmlDeviceGetPowerUsage {
            let mut v = 0;
            if ok(unsafe { g(h, &mut v) }) {
                s.power_mw = Some(v);
            }
        }
        if let Some(g) = f.nvmlDeviceGetPerformanceState {
            let mut v = 0;
            if ok(unsafe { g(h, &mut v) }) {
                s.pstate = Some(v);
            }
        }
        if let Some(g) = f.nvmlDeviceGetCurrentClocksThrottleReasons {
            let mut v = 0;
            if ok(unsafe { g(h, &mut v) }) {
                s.throttle = Some(v);
            }
        }
        s
    }

    /// Processes with a CUDA context on this GPU. `None` when the driver
    /// does not report them (WSL, some containers).
    pub fn processes(&self) -> Option<Vec<Proc>> {
        let f = &self.nvml.f;
        let h = self.handle;
        let unknown = |m: u64| (m != u64::MAX && m != 0).then_some(m);
        if let Some(g) = f
            .nvmlDeviceGetComputeRunningProcesses_v3
            .or(f.nvmlDeviceGetComputeRunningProcesses_v2)
        {
            let mut n = 0u32;
            let mut buf: Vec<ProcessInfo> = Vec::new();
            for _ in 0..3 {
                buf.resize(n as usize + 8, ProcessInfo::default());
                n = buf.len() as u32;
                let r = unsafe { g(h, &mut n, buf.as_mut_ptr()) };
                if ok(r) {
                    buf.truncate(n as usize);
                    return Some(
                        buf.iter()
                            .map(|p| Proc {
                                pid: p.pid,
                                mem: unknown(p.used_gpu_memory),
                            })
                            .collect(),
                    );
                }
                if r != NVML_ERROR_INSUFFICIENT_SIZE {
                    return None;
                }
            }
            return None;
        }
        let g = f.nvmlDeviceGetComputeRunningProcesses?;
        let mut buf = vec![ProcessInfoV1::default(); 64];
        let mut n = buf.len() as u32;
        if !ok(unsafe { g(h, &mut n, buf.as_mut_ptr()) }) {
            return None;
        }
        buf.truncate(n as usize);
        Some(
            buf.iter()
                .map(|p| Proc {
                    pid: p.pid,
                    mem: unknown(p.used_gpu_memory),
                })
                .collect(),
        )
    }
}

// ------------------------------------------------------------- parsing --

#[derive(Debug, PartialEq)]
pub enum Visible {
    Index(u32),
    Uuid(String),
}

/// Parse `CUDA_VISIBLE_DEVICES`. CUDA stops at the first entry it cannot
/// use, so this does too.
pub fn parse_visible(v: &str) -> Vec<Visible> {
    let mut out = Vec::new();
    for part in v.split(',').map(str::trim) {
        if let Ok(i) = part.parse::<u32>() {
            out.push(Visible::Index(i));
        } else if part.starts_with("GPU-") {
            out.push(Visible::Uuid(part.to_string()));
        } else {
            break;
        }
    }
    out
}

/// Short names of the reasons NVML gives for holding the clocks down.
pub fn throttle_names(bits: u64) -> Vec<&'static str> {
    const NAMES: [(u64, &str); 9] = [
        (0x1, "idle"),
        (0x2, "app clocks"),
        (0x4, "power cap"),
        (0x8, "hw slowdown"),
        (0x10, "sync boost"),
        (0x20, "sw thermal"),
        (0x40, "hw thermal"),
        (0x80, "power brake"),
        (0x100, "display clock"),
    ];
    NAMES
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .map(|(_, n)| *n)
        .collect()
}

/// Process name from `/proc`, when it is readable.
pub fn proc_name(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "?".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_devices() {
        assert_eq!(
            parse_visible("1,2"),
            vec![Visible::Index(1), Visible::Index(2)]
        );
        assert_eq!(
            parse_visible("GPU-ab12, 3"),
            vec![Visible::Uuid("GPU-ab12".into()), Visible::Index(3)]
        );
        // CUDA ignores everything after an invalid entry.
        assert_eq!(parse_visible("0,x,1"), vec![Visible::Index(0)]);
        assert_eq!(parse_visible(""), vec![]);
    }

    #[test]
    fn throttle() {
        assert_eq!(throttle_names(0), Vec::<&str>::new());
        assert_eq!(throttle_names(0x1 | 0x4), vec!["idle", "power cap"]);
    }

    #[test]
    fn process_info_layout() {
        assert_eq!(std::mem::size_of::<ProcessInfo>(), 24);
        assert_eq!(std::mem::size_of::<ProcessInfoV1>(), 16);
    }
}
