//! Ultra-lightweight background system metrics collector (CPU, RAM, GPU, SSD MB/s).
//! Uses only Win32 (`GetSystemTimes`, `GlobalMemoryStatusEx`) + PDH (`pdh.dll`) for SSD MB/s
//! and GPU 3D utilization. **Zero subprocess spawns** and **no 25 MB `nvml.dll` load**.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

/// Lock-free active flag paired with a condvar so the background collector
/// sleeps with zero periodic wakeups when the System monitor is hidden/collapsed.
pub struct SysStatsGate {
    active: AtomicBool,
    mu: Mutex<bool>,
    cv: Condvar,
}

impl SysStatsGate {
    fn new(initial: bool) -> Self {
        Self {
            active: AtomicBool::new(initial),
            mu: Mutex::new(initial),
            cv: Condvar::new(),
        }
    }

    pub fn set_active(&self, on: bool) {
        let prev = self.active.swap(on, Ordering::Relaxed);
        if prev != on {
            if let Ok(mut g) = self.mu.lock() {
                *g = on;
                if on {
                    self.cv.notify_all();
                }
            }
        }
    }

    #[cfg(windows)]
    fn wait_until_active(&self) {
        if self.active.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut g) = self.mu.lock() {
            while !*g && !self.active.load(Ordering::Relaxed) {
                g = match self.cv.wait(g) {
                    Ok(v) => v,
                    Err(e) => e.into_inner(),
                };
            }
        }
    }
}

pub const HISTORY_LEN: usize = 36;

#[derive(Debug, Clone, Default)]
pub struct SysSnapshot {
    pub cpu_pct: f32,
    pub ram_pct: f32,
    pub ram_used_gb: f32,
    pub ram_total_gb: f32,
    pub gpu_pct: f32,
    #[allow(dead_code)]
    pub ssd_pct: f32,
    pub ssd_mb_s: f32,
    pub cpu_hist: VecDeque<f32>,
    pub ram_hist: VecDeque<f32>,
    pub gpu_hist: VecDeque<f32>,
    pub ssd_hist: VecDeque<f32>,
}

fn push_sample(q: &mut VecDeque<f32>, v: f32) {
    if q.len() >= HISTORY_LEN {
        q.pop_front();
    }
    q.push_back(v);
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::ptr;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn u64(self) -> u64 {
            ((self.high as u64) << 32) | (self.low as u64)
        }
    }

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }

    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(data_source: *const u16, user_data: usize, query: *mut *mut c_void) -> i32;
        fn PdhAddEnglishCounterW(
            query: *mut c_void,
            counter_path: *const u16,
            user_data: usize,
            counter: *mut *mut c_void,
        ) -> i32;
        fn PdhCollectQueryData(query: *mut c_void) -> i32;
        fn PdhGetFormattedCounterValue(
            counter: *mut c_void,
            format: u32,
            counter_type: *mut u32,
            value: *mut PdhFmtCounterValue,
        ) -> i32;
        fn PdhGetFormattedCounterArrayW(
            counter: *mut c_void,
            format: u32,
            buf_size: *mut u32,
            item_count: *mut u32,
            item_buffer: *mut PdhFmtCounterValueItemW,
        ) -> i32;
        fn PdhCloseQuery(query: *mut c_void) -> i32;
    }

    pub fn read_ram_info() -> (f32, f32, f32) {
        let mut ms = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        unsafe {
            if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_total_phys > 0 {
                let total_gb = ms.ull_total_phys as f64 / (1024.0 * 1024.0 * 1024.0);
                let used_gb = ms.ull_total_phys.saturating_sub(ms.ull_avail_phys) as f64
                    / (1024.0 * 1024.0 * 1024.0);
                let pct = ((used_gb / total_gb) * 100.0).clamp(0.0, 100.0) as f32;
                return (pct, used_gb as f32, total_gb as f32);
            }
        }
        (0.0, 0.0, 0.0)
    }

    pub fn read_cpu_times() -> Option<(u64, u64)> {
        let mut idle = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        unsafe {
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0 {
                let total = kernel.u64().saturating_add(user.u64());
                return Some((idle.u64(), total));
            }
        }
        None
    }

    /// Single zero-subprocess PDH query for SSD MB/s + GPU 3D utilization (saves ~25 MB vs `nvml.dll`).
    /// Reuses its scratch buffer across samples to avoid per-tick heap allocations.
    pub struct PdhMonitor {
        query: *mut c_void,
        disk_counter: *mut c_void,
        gpu_counter: *mut c_void,
        gpu_buf: Vec<usize>,
    }

    impl PdhMonitor {
        pub fn new() -> Option<Self> {
            let mut query: *mut c_void = ptr::null_mut();
            let mut disk_counter: *mut c_void = ptr::null_mut();
            let mut gpu_counter: *mut c_void = ptr::null_mut();
            let disk_path: Vec<u16> = "\\LogicalDisk(D:)\\Disk Bytes/sec\0"
                .encode_utf16()
                .collect();
            let gpu_path: Vec<u16> = "\\GPU Engine(*engtype_3D)\\Utilization Percentage\0"
                .encode_utf16()
                .collect();
            unsafe {
                if PdhOpenQueryW(ptr::null(), 0, &mut query) != 0 || query.is_null() {
                    return None;
                }
                let _ = PdhAddEnglishCounterW(query, disk_path.as_ptr(), 0, &mut disk_counter);
                let _ = PdhAddEnglishCounterW(query, gpu_path.as_ptr(), 0, &mut gpu_counter);
                if disk_counter.is_null() && gpu_counter.is_null() {
                    PdhCloseQuery(query);
                    return None;
                }
                let _ = PdhCollectQueryData(query);
            }
            Some(Self {
                query,
                disk_counter,
                gpu_counter,
                gpu_buf: Vec::new(),
            })
        }

        pub fn sample(&mut self) -> (f32, f32) {
            unsafe {
                if PdhCollectQueryData(self.query) != 0 {
                    return (0.0, 0.0);
                }
                let ssd_mb_s = if !self.disk_counter.is_null() {
                    let mut val = PdhFmtCounterValue {
                        c_status: 0,
                        double_value: 0.0,
                    };
                    if PdhGetFormattedCounterValue(
                        self.disk_counter,
                        PDH_FMT_DOUBLE,
                        ptr::null_mut(),
                        &mut val,
                    ) == 0
                        && val.double_value.is_finite()
                        && val.double_value >= 0.0
                    {
                        (val.double_value / (1024.0 * 1024.0)) as f32
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let gpu_pct = if !self.gpu_counter.is_null() {
                    // Wildcard `*engtype_3D` has many instances (one per PID/adapter/engine).
                    // Use PdhGetFormattedCounterArrayW and sum all active 3D engines!
                    let mut buf_size: u32 = 0;
                    let mut item_count: u32 = 0;
                    let first = PdhGetFormattedCounterArrayW(
                        self.gpu_counter,
                        PDH_FMT_DOUBLE,
                        &mut buf_size,
                        &mut item_count,
                        ptr::null_mut(),
                    ) as u32;
                    if first == PDH_MORE_DATA && buf_size > 0 {
                        let align = std::mem::align_of::<PdhFmtCounterValueItemW>();
                        let cap = (buf_size as usize).div_ceil(align);
                        if self.gpu_buf.len() < cap {
                            self.gpu_buf.resize(cap, 0);
                        }
                        let items_ptr = self.gpu_buf.as_mut_ptr() as *mut PdhFmtCounterValueItemW;
                        if PdhGetFormattedCounterArrayW(
                            self.gpu_counter,
                            PDH_FMT_DOUBLE,
                            &mut buf_size,
                            &mut item_count,
                            items_ptr,
                        ) == 0
                        {
                            let mut sum = 0.0_f64;
                            for i in 0..item_count as usize {
                                let item = &*items_ptr.add(i);
                                if item.fmt_value.c_status == 0
                                    && item.fmt_value.double_value.is_finite()
                                    && item.fmt_value.double_value > 0.0
                                {
                                    sum += item.fmt_value.double_value;
                                }
                            }
                            (sum as f32).clamp(0.0, 100.0)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                (ssd_mb_s, gpu_pct)
            }
        }
    }

    impl Drop for PdhMonitor {
        fn drop(&mut self) {
            if !self.query.is_null() {
                unsafe {
                    PdhCloseQuery(self.query);
                }
            }
        }
    }
}

pub fn spawn_collector() -> (Arc<Mutex<SysSnapshot>>, Arc<SysStatsGate>) {
    let shared = Arc::new(Mutex::new(SysSnapshot::default()));
    let gate = Arc::new(SysStatsGate::new(true));
    let bg = Arc::clone(&shared);
    let bg_gate = Arc::clone(&gate);

    thread::spawn(move || {
        #[cfg(windows)]
        {
            let mut prev = imp::read_cpu_times();
            let mut pdh = imp::PdhMonitor::new();
            // Seed RAM immediately and take a quick 200ms warm delta so CPU/GPU/SSD
            // don't sit at 0% on startup.
            let (initial_ram, initial_used, initial_total) = imp::read_ram_info();
            if let Ok(mut g) = bg.lock() {
                g.ram_pct = initial_ram;
                g.ram_used_gb = initial_used;
                g.ram_total_gb = initial_total;
                push_sample(&mut g.ram_hist, initial_ram / 100.0);
            }
            thread::sleep(Duration::from_millis(200));

            loop {
                bg_gate.wait_until_active();
                let cur = imp::read_cpu_times();
                let cpu_pct = match (prev, cur) {
                    (Some((pi, pt)), Some((ci, ct))) if ct > pt => {
                        let d_idle = ci.saturating_sub(pi) as f64;
                        let d_tot = (ct - pt) as f64;
                        ((1.0 - d_idle / d_tot) * 100.0).clamp(0.0, 100.0) as f32
                    }
                    _ => 0.0,
                };
                prev = cur;
                let (ram_pct, ram_used_gb, ram_total_gb) = imp::read_ram_info();
                let (ssd_mb_s, gpu_pct) = pdh
                    .as_mut()
                    .map(imp::PdhMonitor::sample)
                    .unwrap_or((0.0, 0.0));
                if let Ok(mut g) = bg.lock() {
                    g.cpu_pct = cpu_pct;
                    g.ram_pct = ram_pct;
                    g.ram_used_gb = ram_used_gb;
                    g.ram_total_gb = ram_total_gb;
                    g.gpu_pct = gpu_pct;
                    g.ssd_mb_s = ssd_mb_s;
                    push_sample(&mut g.cpu_hist, cpu_pct / 100.0);
                    push_sample(&mut g.ram_hist, ram_pct / 100.0);
                    push_sample(&mut g.gpu_hist, gpu_pct / 100.0);
                    push_sample(&mut g.ssd_hist, (ssd_mb_s / 3500.0).clamp(0.0, 1.0));
                }
                thread::sleep(Duration::from_millis(1200));
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (bg, bg_gate);
        }
    });
    (shared, gate)
}
