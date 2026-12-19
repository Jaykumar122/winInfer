//! Lightweight background system metrics collector (CPU, RAM, GPU, SSD %).
//! Zero external crate dependencies; polls every 1.5s on a detached thread so the UI never stalls.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

pub const HISTORY_LEN: usize = 36;

#[derive(Debug, Clone, Default)]
pub struct SysSnapshot {
    pub cpu_pct: f32,
    pub ram_pct: f32,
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
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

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

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free_avail: *mut u64,
            total_bytes: *mut u64,
            total_free: *mut u64,
        ) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    pub fn read_ram_pct() -> f32 {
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
        let _ = CloseHandle;
        unsafe {
            if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_total_phys > 0 {
                return ms.dw_memory_load as f32;
            }
        }
        0.0
    }

    pub fn read_ssd_pct() -> f32 {
        let wide: Vec<u16> = "D:\\\0".encode_utf16().collect();
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        unsafe {
            if GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free) != 0
                && total > 0
            {
                let used = total.saturating_sub(total_free);
                return (used as f64 / total as f64 * 100.0) as f32;
            }
        }
        0.0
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

    pub fn read_ssd_mb_s() -> f32 {
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_PerfFormattedData_PerfDisk_LogicalDisk -Filter \"Name='D:'\").DiskBytesPersec",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                if let Ok(s) = std::str::from_utf8(&o.stdout) {
                    if let Ok(bps) = s.trim().parse::<f64>() {
                        return (bps / (1024.0 * 1024.0)) as f32;
                    }
                }
            }
        }
        0.0
    }

    pub fn read_gpu_pct() -> f32 {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                if let Ok(s) = std::str::from_utf8(&o.stdout) {
                    if let Some(first) = s.lines().next() {
                        if let Ok(v) = first.trim().parse::<f32>() {
                            return v.clamp(0.0, 100.0);
                        }
                    }
                }
            }
        }
        0.0
    }
}

pub fn spawn_collector() -> Arc<Mutex<SysSnapshot>> {
    let shared = Arc::new(Mutex::new(SysSnapshot::default()));
    let bg = Arc::clone(&shared);
    thread::spawn(move || {
        #[cfg(windows)]
        {
            let mut prev = imp::read_cpu_times();
            loop {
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
                let ram_pct = imp::read_ram_pct();
                let ssd_pct = imp::read_ssd_pct();
                let ssd_mb_s = imp::read_ssd_mb_s();
                let gpu_pct = imp::read_gpu_pct();
                if let Ok(mut g) = bg.lock() {
                    g.cpu_pct = cpu_pct;
                    g.ram_pct = ram_pct;
                    g.gpu_pct = gpu_pct;
                    g.ssd_pct = ssd_pct;
                    g.ssd_mb_s = ssd_mb_s;
                    push_sample(&mut g.cpu_hist, cpu_pct / 100.0);
                    push_sample(&mut g.ram_hist, ram_pct / 100.0);
                    push_sample(&mut g.gpu_hist, gpu_pct / 100.0);
                    push_sample(&mut g.ssd_hist, (ssd_mb_s / 3500.0).clamp(0.0, 1.0));
                }
                thread::sleep(Duration::from_millis(1500));
            }
        }
        #[cfg(not(windows))]
        {
            let _ = bg;
        }
    });
    shared
}
