//! `heidtrace launch-mix`: a known mix of kernel launches, used to check the
//! probes against exact counts.
//!
//! The command calls the CUDA driver API in `libcuda.so.1` directly, so every
//! probed call is made by this program and the expected count is exact:
//! - `--warmup` launches with `cuLaunchKernel` before anything is measured;
//! - one CUDA graph captured from `--graph-kernels` `cuLaunchKernel` calls;
//! - `--eager` launches with `cuLaunchKernel`;
//! - `--ex` launches with `cuLaunchKernelEx`, the path Triton kernels use;
//! - `--replays` launches of the graph with `cuGraphLaunch`.
//!
//! Every kernel adds one to each element of a buffer, so the buffer read back
//! at the end shows how many kernels ran on the GPU.
//!
//! `heidtrace launch-mix --check <run-dir>` compares the counts printed by a
//! run under `scripts/run.sh launch-count` with the counts of the probe.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

use crate::json::{self, Value};

pub struct Options {
    pub warmup: u32,
    pub eager: u32,
    pub ex: u32,
    pub graph_kernels: u32,
    pub replays: u32,
    pub check: Option<std::path::PathBuf>,
}

// ------------------------------------------------------------- the kernel --

/// `add_one(unsigned *p, unsigned n)`: p[i] += 1 for every i < n.
const PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry add_one(
    .param .u64 add_one_p,
    .param .u32 add_one_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [add_one_p];
    ld.param.u32 %r1, [add_one_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];
    add.u32 %r7, %r6, 1;
    st.global.u32 [%rd4], %r7;
DONE:
    ret;
}
"#;

const ELEMENTS: u32 = 1 << 20;
const BLOCK: u32 = 256;

// ------------------------------------------------------- the driver API --

type Ptr = *mut c_void;
type Res = i32;

#[repr(C)]
struct LaunchConfig {
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    stream: Ptr,
    attrs: Ptr,
    num_attrs: u32,
}

extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> Ptr;
    fn dlsym(handle: Ptr, name: *const c_char) -> Ptr;
    fn dlerror() -> *const c_char;
    fn getpid() -> i32;
}

macro_rules! driver {
    ($($name:ident: fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Driver {
            $($name: unsafe extern "C" fn($($arg),*) -> Res,)*
            cuGetErrorName: unsafe extern "C" fn(Res, *mut *const c_char) -> Res,
        }

        impl Driver {
            fn load() -> Result<Self, String> {
                let lib = CString::new("libcuda.so.1").unwrap();
                let h = unsafe { dlopen(lib.as_ptr(), 2) }; // RTLD_NOW
                if h.is_null() {
                    let e = unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
                    return Err(format!("cannot open libcuda.so.1: {e}"));
                }
                let sym = |name: &str| -> Result<Ptr, String> {
                    let c = CString::new(name).unwrap();
                    let p = unsafe { dlsym(h, c.as_ptr()) };
                    if p.is_null() { Err(format!("libcuda has no {name}")) } else { Ok(p) }
                };
                Ok(Driver {
                    $($name: unsafe { std::mem::transmute::<Ptr, unsafe extern "C" fn($($arg),*) -> Res>(sym(stringify!($name))?) },)*
                    cuGetErrorName: unsafe { std::mem::transmute::<Ptr, unsafe extern "C" fn(Res, *mut *const c_char) -> Res>(sym("cuGetErrorName")?) },
                })
            }
        }
    };
}

driver! {
    cuInit: fn(u32);
    cuDriverGetVersion: fn(*mut i32);
    cuDeviceGet: fn(*mut i32, i32);
    cuDeviceGetName: fn(*mut c_char, i32, i32);
    cuDevicePrimaryCtxRetain: fn(*mut Ptr, i32);
    cuCtxSetCurrent: fn(Ptr);
    cuModuleLoadData: fn(*mut Ptr, *const c_void);
    cuModuleGetFunction: fn(*mut Ptr, Ptr, *const c_char);
    cuMemAlloc_v2: fn(*mut u64, usize);
    cuMemsetD32_v2: fn(u64, u32, usize);
    cuMemcpyDtoH_v2: fn(*mut c_void, u64, usize);
    cuStreamCreate: fn(*mut Ptr, u32);
    cuStreamSynchronize: fn(Ptr);
    cuLaunchKernel: fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr);
    cuLaunchKernelEx: fn(*const LaunchConfig, Ptr, *mut Ptr, *mut Ptr);
    cuStreamBeginCapture_v2: fn(Ptr, i32);
    cuStreamEndCapture: fn(Ptr, *mut Ptr);
    cuGraphInstantiateWithFlags: fn(*mut Ptr, Ptr, u64);
    cuGraphLaunch: fn(Ptr, Ptr);
}

impl Driver {
    fn check(&self, what: &str, r: Res) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        unsafe { (self.cuGetErrorName)(r, &mut name) };
        let name = if name.is_null() {
            "unknown".into()
        } else {
            unsafe { CStr::from_ptr(name) }.to_string_lossy()
        };
        Err(format!("{what} failed: {name} ({r})"))
    }
}

// -------------------------------------------------------------------- run --

pub fn run(o: Options) -> Result<(), String> {
    if let Some(dir) = &o.check {
        return check(dir);
    }
    crate::session::check_gpu()?;
    let d = Driver::load()?;
    let ck = |what: &str, r: Res| d.check(what, r);
    let null: Ptr = std::ptr::null_mut();

    let mut version = 0;
    let mut dev = 0;
    let mut name = [0 as c_char; 128];
    let mut ctx = null;
    let mut module = null;
    let mut func = null;
    let mut buf = 0u64;
    let mut stream = null;
    let mut graph = null;
    let mut exec = null;
    let mut n = ELEMENTS;
    let grid = ELEMENTS.div_ceil(BLOCK);

    unsafe {
        ck("cuInit", (d.cuInit)(0))?;
        ck("cuDriverGetVersion", (d.cuDriverGetVersion)(&mut version))?;
        ck("cuDeviceGet", (d.cuDeviceGet)(&mut dev, 0))?;
        ck(
            "cuDeviceGetName",
            (d.cuDeviceGetName)(name.as_mut_ptr(), name.len() as i32, dev),
        )?;
        ck(
            "cuDevicePrimaryCtxRetain",
            (d.cuDevicePrimaryCtxRetain)(&mut ctx, dev),
        )?;
        ck("cuCtxSetCurrent", (d.cuCtxSetCurrent)(ctx))?;
        let ptx = CString::new(PTX).unwrap();
        ck(
            "cuModuleLoadData",
            (d.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void),
        )?;
        let fname = CString::new("add_one").unwrap();
        ck(
            "cuModuleGetFunction",
            (d.cuModuleGetFunction)(&mut func, module, fname.as_ptr()),
        )?;
        ck(
            "cuMemAlloc",
            (d.cuMemAlloc_v2)(&mut buf, ELEMENTS as usize * 4),
        )?;
        ck("cuMemsetD32", (d.cuMemsetD32_v2)(buf, 0, ELEMENTS as usize))?;
        ck("cuStreamCreate", (d.cuStreamCreate)(&mut stream, 1))?; // CU_STREAM_NON_BLOCKING
    }
    let mut params: [Ptr; 2] = [&mut buf as *mut u64 as Ptr, &mut n as *mut u32 as Ptr];
    let launch = |params: &mut [Ptr; 2]| unsafe {
        ck(
            "cuLaunchKernel",
            (d.cuLaunchKernel)(
                func,
                grid,
                1,
                1,
                BLOCK,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
        )
    };

    unsafe {
        for _ in 0..o.warmup {
            launch(&mut params)?;
        }
        ck("cuStreamSynchronize", (d.cuStreamSynchronize)(stream))?;
        // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        ck(
            "cuStreamBeginCapture",
            (d.cuStreamBeginCapture_v2)(stream, 1),
        )?;
        for _ in 0..o.graph_kernels {
            launch(&mut params)?;
        }
        ck(
            "cuStreamEndCapture",
            (d.cuStreamEndCapture)(stream, &mut graph),
        )?;
        ck(
            "cuGraphInstantiate",
            (d.cuGraphInstantiateWithFlags)(&mut exec, graph, 0),
        )?;

        // the measured part
        for _ in 0..o.eager {
            launch(&mut params)?;
        }
        let cfg = LaunchConfig {
            grid: [grid, 1, 1],
            block: [BLOCK, 1, 1],
            shared: 0,
            stream,
            attrs: null,
            num_attrs: 0,
        };
        for _ in 0..o.ex {
            ck(
                "cuLaunchKernelEx",
                (d.cuLaunchKernelEx)(&cfg, func, params.as_mut_ptr(), std::ptr::null_mut()),
            )?;
        }
        for _ in 0..o.replays {
            ck("cuGraphLaunch", (d.cuGraphLaunch)(exec, stream))?;
        }
        ck("cuStreamSynchronize", (d.cuStreamSynchronize)(stream))?;
    }

    let mut host = vec![0u32; ELEMENTS as usize];
    unsafe {
        ck(
            "cuMemcpyDtoH",
            (d.cuMemcpyDtoH_v2)(host.as_mut_ptr() as *mut c_void, buf, ELEMENTS as usize * 4),
        )?;
    }
    let kernels = o.warmup + o.eager + o.ex + o.replays * o.graph_kernels;
    let wrong = host.iter().filter(|&&v| v != kernels).count();
    let device = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    println!("{{");
    println!(" \"pid\": {},", unsafe { getpid() });
    println!(" \"device\": {},", json::quote(&device));
    println!(" \"driver_version\": {version},");
    println!(
        " \"settings\": {{\"warmup\": {}, \"graph_kernels\": {}, \"eager\": {}, \"ex\": {}, \"replays\": {}}},",
        o.warmup, o.graph_kernels, o.eager, o.ex, o.replays
    );
    println!(
        " \"calls\": {{\"cuLaunchKernel\": {}, \"cuLaunchKernelEx\": {}, \"cuGraphLaunch\": {}}},",
        o.warmup + o.graph_kernels + o.eager,
        o.ex,
        o.replays
    );
    println!(" \"gpu_kernels\": {kernels},");
    println!(" \"buffer_wrong_elements\": {wrong}");
    println!("}}");
    if wrong > 0 {
        return Err(format!("{wrong} buffer elements are not {kernels}"));
    }
    Ok(())
}

/// Compare the calls printed by launch-mix (target.log) with the probe counts
/// (probe.out) of one `scripts/run.sh launch-count` run.
fn check(dir: &Path) -> Result<(), String> {
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name))
            .map_err(|e| format!("{}: {e}", dir.join(name).display()))
    };
    let log = read("target.log")?;
    let start = log.find('{').ok_or("no launch-mix output in target.log")?;
    let end = log.rfind('}').ok_or("no launch-mix output in target.log")?;
    let printed = json::parse(&log[start..=end])?;
    let pid = printed
        .get("pid")
        .and_then(Value::as_i64)
        .ok_or("target.log has no pid")?;
    let calls = printed.get("calls").ok_or("target.log has no calls")?;

    let mut probe: Vec<(String, i64)> = Vec::new();
    for line in read("probe.out")?.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() == 3 && f[0].parse::<i64>().ok() == Some(pid) {
            probe.push((f[1].to_string(), f[2].parse().unwrap_or(-1)));
        }
    }
    let mut ok = true;
    println!("{:<18} {:>10} {:>10}", "function", "program", "probe");
    for name in ["cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch"] {
        let want = calls.get(name).and_then(Value::as_i64).unwrap_or(0);
        let got: i64 = probe
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, c)| c)
            .sum();
        let mark = if want == got { "ok" } else { "DIFFERENT" };
        ok &= want == got;
        println!("{name:<18} {want:>10} {got:>10}  {mark}");
    }
    for (name, count) in &probe {
        if !["cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch"].contains(&name.as_str()) {
            println!("{name:<18} {:>10} {count:>10}  not called by launch-mix", 0);
            ok = false;
        }
    }
    if ok {
        println!("all counts match for pid {pid}");
        Ok(())
    } else {
        Err(format!("counts differ for pid {pid}"))
    }
}
