//! Physical-core-pinned parallel execution helper (zero external dependencies).

use std::thread;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadAffinityMask(h_thread: *mut std::ffi::c_void, dw_thread_affinity_mask: usize) -> usize;
}

/// Pin current thread to a specific logical CPU index (e.g. 0,2,4,6,8,10 for Zen 2 physical cores).
pub fn pin_current_thread(logical_core: usize) {
    #[cfg(windows)]
    unsafe {
        if logical_core < 64 {
            let mask = 1usize << logical_core;
            let _ = SetThreadAffinityMask(GetCurrentThread(), mask);
        }
    }
    #[cfg(not(windows))]
    let _ = logical_core;
}

/// Execute `f(tid, n_threads)` across `n_threads` scoped threads pinned to physical cores (0,2,4,...).
pub fn parallel_physical<F>(n_threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let n = n_threads.max(1);
    if n == 1 {
        pin_current_thread(0);
        f(0, 1);
        return;
    }
    thread::scope(|s| {
        for tid in 0..n {
            let f_ref = &f;
            s.spawn(move || {
                pin_current_thread(tid * 2);
                f_ref(tid, n);
            });
        }
    });
}
