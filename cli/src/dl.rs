//! Minimal `dlopen` wrapper for the NVIDIA libraries the CLI loads at run
//! time (`libnvidia-ml.so.1`, `libcuda.so.1`). Loading them this way keeps the
//! binary free of build-time CUDA dependencies, so one build runs on any
//! machine with an NVIDIA driver, and still starts on one without.

use std::ffi::{c_char, c_void, CStr, CString};

extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: i32 = 2;

/// An opened shared library. It is never closed: the libraries stay loaded
/// for the life of the process, as the driver expects.
pub struct Lib {
    handle: *mut c_void,
    name: String,
}

impl Lib {
    pub fn open(name: &str) -> Result<Lib, String> {
        let c = CString::new(name).map_err(|_| format!("bad library name {name:?}"))?;
        let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let e = unsafe { dlerror() };
            let why = if e.is_null() {
                "unknown error".to_string()
            } else {
                unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
            };
            return Err(format!("cannot open {name}: {why}"));
        }
        Ok(Lib {
            handle,
            name: name.to_string(),
        })
    }

    /// The address of `symbol`, or `None` if the library does not export it
    /// (an older driver, for example).
    pub fn find(&self, symbol: &str) -> Option<*mut c_void> {
        let c = CString::new(symbol).ok()?;
        let p = unsafe { dlsym(self.handle, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    }

    pub fn need(&self, symbol: &str) -> Result<*mut c_void, String> {
        self.find(symbol)
            .ok_or_else(|| format!("{} has no {symbol}", self.name))
    }
}

/// Read a NUL-terminated C string out of a fixed buffer.
pub fn c_buf(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
