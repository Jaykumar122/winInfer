//! Native Windows 11 Snap Layouts support for frameless `eframe`/`winit` windows.
//! Subclasses the main HWND with `SetWindowSubclass`, returns `HTMAXBUTTON` (9) in
//! `WM_NCHITTEST` over the custom Maximize/Restore button, and enables native rounded corners.

use eframe::egui::Rect;
use std::sync::atomic::{AtomicI32, Ordering};

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;

    type Hwnd = *mut c_void;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;
    type SubclassProc =
        unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam, usize, usize) -> Lresult;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point {
        x: i32,
        y: i32,
    }

    const WM_NCHITTEST: u32 = 0x0084;
    const WM_NCLBUTTONDOWN: u32 = 0x00A1;
    const WM_NCLBUTTONUP: u32 = 0x00A2;
    const HTMAXBUTTON: Lresult = 9;
    const HTLEFT: Lresult = 10;
    const HTRIGHT: Lresult = 11;
    const HTTOP: Lresult = 12;
    const HTTOPLEFT: Lresult = 13;
    const HTTOPRIGHT: Lresult = 14;
    const HTBOTTOM: Lresult = 15;
    const HTBOTTOMLEFT: Lresult = 16;
    const HTBOTTOMRIGHT: Lresult = 17;
    const RESIZE_BORDER_PX: i32 = 7;
    const SW_MAXIMIZE: i32 = 3;
    const SW_RESTORE: i32 = 9;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_ROUND: u32 = 2;
    const SUBCLASS_ID: usize = 0x5749_4E49; // "WINI"

    static MAX_LEFT: AtomicI32 = AtomicI32::new(0);
    static MAX_TOP: AtomicI32 = AtomicI32::new(0);
    static MAX_RIGHT: AtomicI32 = AtomicI32::new(0);
    static MAX_BOTTOM: AtomicI32 = AtomicI32::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RectW {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn ScreenToClient(hwnd: Hwnd, pt: *mut Point) -> i32;
        fn GetClientRect(hwnd: Hwnd, rect: *mut RectW) -> i32;
        fn IsZoomed(hwnd: Hwnd) -> i32;
        fn ShowWindow(hwnd: Hwnd, cmd_show: i32) -> i32;
        fn GetActiveWindow() -> Hwnd;
        fn FindWindowW(class_name: *const u16, window_name: *const u16) -> Hwnd;
    }

    #[link(name = "comctl32")]
    extern "system" {
        fn SetWindowSubclass(
            hwnd: Hwnd,
            pfn_subclass: SubclassProc,
            u_id_subclass: usize,
            dw_ref_data: usize,
        ) -> i32;
        fn DefSubclassProc(hwnd: Hwnd, u_msg: u32, w_param: Wparam, l_param: Lparam) -> Lresult;
    }

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: Hwnd,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    fn point_in_max_btn(hwnd: Hwnd, l_param: Lparam) -> bool {
        let sx = (l_param & 0xFFFF) as i16 as i32;
        let sy = ((l_param >> 16) & 0xFFFF) as i16 as i32;
        let mut pt = Point { x: sx, y: sy };
        unsafe {
            if ScreenToClient(hwnd, &mut pt) == 0 {
                return false;
            }
        }
        let l = MAX_LEFT.load(Ordering::Relaxed);
        let t = MAX_TOP.load(Ordering::Relaxed);
        let r = MAX_RIGHT.load(Ordering::Relaxed);
        let b = MAX_BOTTOM.load(Ordering::Relaxed);
        r > l && b > t && pt.x >= l && pt.x <= r && pt.y >= t && pt.y <= b
    }

    fn resize_hit_test(hwnd: Hwnd, l_param: Lparam) -> Option<Lresult> {
        unsafe {
            if IsZoomed(hwnd) != 0 {
                return None;
            }
            let sx = (l_param & 0xFFFF) as i16 as i32;
            let sy = ((l_param >> 16) & 0xFFFF) as i16 as i32;
            let mut pt = Point { x: sx, y: sy };
            if ScreenToClient(hwnd, &mut pt) == 0 {
                return None;
            }
            let mut rc = RectW {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetClientRect(hwnd, &mut rc) == 0 {
                return None;
            }
            let on_left = pt.x < RESIZE_BORDER_PX;
            let on_right = pt.x >= rc.right - RESIZE_BORDER_PX;
            let on_top = pt.y < RESIZE_BORDER_PX;
            let on_bottom = pt.y >= rc.bottom - RESIZE_BORDER_PX;
            match (on_left, on_right, on_top, on_bottom) {
                (true, _, true, _) => Some(HTTOPLEFT),
                (_, true, true, _) => Some(HTTOPRIGHT),
                (true, _, _, true) => Some(HTBOTTOMLEFT),
                (_, true, _, true) => Some(HTBOTTOMRIGHT),
                (true, _, _, _) => Some(HTLEFT),
                (_, true, _, _) => Some(HTRIGHT),
                (_, _, true, _) => Some(HTTOP),
                (_, _, _, true) => Some(HTBOTTOM),
                _ => None,
            }
        }
    }

    unsafe extern "system" fn subclass_proc(
        hwnd: Hwnd,
        u_msg: u32,
        w_param: Wparam,
        l_param: Lparam,
        _u_id_subclass: usize,
        _dw_ref_data: usize,
    ) -> Lresult {
        match u_msg {
            WM_NCHITTEST => {
                if let Some(edge) = resize_hit_test(hwnd, l_param) {
                    return edge;
                }
                if point_in_max_btn(hwnd, l_param) {
                    return HTMAXBUTTON;
                }
            }
            WM_NCLBUTTONDOWN if w_param as Lresult == HTMAXBUTTON => {
                return 0;
            }
            WM_NCLBUTTONUP if w_param as Lresult == HTMAXBUTTON => {
                let zoomed = unsafe { IsZoomed(hwnd) != 0 };
                unsafe {
                    ShowWindow(hwnd, if zoomed { SW_RESTORE } else { SW_MAXIMIZE });
                }
                return 0;
            }
            _ => {}
        }
        unsafe { DefSubclassProc(hwnd, u_msg, w_param, l_param) }
    }

    pub fn install(window_title: &str) {
        let mut wide: Vec<u16> = window_title.encode_utf16().collect();
        wide.push(0);
        unsafe {
            let mut hwnd = FindWindowW(std::ptr::null(), wide.as_ptr());
            if hwnd.is_null() {
                hwnd = GetActiveWindow();
            }
            if hwnd.is_null() {
                return;
            }
            let pref: u32 = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&pref as *const u32).cast::<c_void>(),
                std::mem::size_of::<u32>() as u32,
            );
            let _ = SetWindowSubclass(hwnd, subclass_proc, SUBCLASS_ID, 0);
        }
    }

    pub fn update_max_button_rect(rect: Rect, pixels_per_point: f32) {
        MAX_LEFT.store(
            (rect.left() * pixels_per_point).round() as i32,
            Ordering::Relaxed,
        );
        MAX_TOP.store(
            (rect.top() * pixels_per_point).round() as i32,
            Ordering::Relaxed,
        );
        MAX_RIGHT.store(
            (rect.right() * pixels_per_point).round() as i32,
            Ordering::Relaxed,
        );
        MAX_BOTTOM.store(
            (rect.bottom() * pixels_per_point).round() as i32,
            Ordering::Relaxed,
        );
    }

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: Hwnd,
        pidl_root: *const c_void,
        psz_display_name: *mut u16,
        lpsz_title: *const u16,
        ul_flags: u32,
        lpfn: *const c_void,
        l_param: isize,
        i_image: i32,
    }

    const BIF_RETURNONLYFSDIRS: u32 = 0x0000_0001;
    const BIF_NEWDIALOGSTYLE: u32 = 0x0000_0040;
    const MAX_PATH_W: usize = 260;

    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(bi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, psz_path: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(pv: *mut c_void);
    }

    pub fn pick_folder(title: &str) -> Option<std::path::PathBuf> {
        let mut wide_title: Vec<u16> = title.encode_utf16().collect();
        wide_title.push(0);
        let mut display = [0u16; MAX_PATH_W];
        unsafe {
            let mut bi = BrowseInfoW {
                hwnd_owner: GetActiveWindow(),
                pidl_root: std::ptr::null(),
                psz_display_name: display.as_mut_ptr(),
                lpsz_title: wide_title.as_ptr(),
                ul_flags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE,
                lpfn: std::ptr::null(),
                l_param: 0,
                i_image: 0,
            };
            let pidl = SHBrowseForFolderW(&mut bi);
            if pidl.is_null() {
                return None;
            }
            let mut path_buf = [0u16; MAX_PATH_W];
            let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr()) != 0;
            CoTaskMemFree(pidl);
            if !ok {
                return None;
            }
            let len = path_buf.iter().position(|&c| c == 0).unwrap_or(MAX_PATH_W);
            let s = String::from_utf16_lossy(&path_buf[..len]);
            if s.is_empty() {
                None
            } else {
                Some(std::path::PathBuf::from(s))
            }
        }
    }
}

#[cfg(windows)]
pub fn install(window_title: &str) {
    imp::install(window_title);
}

#[cfg(windows)]
pub fn update_max_button_rect(rect: Rect, pixels_per_point: f32) {
    imp::update_max_button_rect(rect, pixels_per_point);
}

#[cfg(windows)]
pub fn pick_folder(title: &str) -> Option<std::path::PathBuf> {
    imp::pick_folder(title)
}

#[cfg(not(windows))]
pub fn install(_window_title: &str) {}

#[cfg(not(windows))]
pub fn update_max_button_rect(_rect: Rect, _pixels_per_point: f32) {}

#[cfg(not(windows))]
pub fn pick_folder(_title: &str) -> Option<std::path::PathBuf> {
    None
}
