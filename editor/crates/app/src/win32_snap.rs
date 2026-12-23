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
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const CLSID_FILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xDC1C_5A9C,
        data2: 0xE88A,
        data3: 0x4DDE,
        data4: [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7],
    };
    const IID_I_FILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xD57C_7288,
        data2: 0xD4AD,
        data3: 0x4768,
        data4: [0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60],
    };
    const CLSID_FILE_SAVE_DIALOG: Guid = Guid {
        data1: 0xC0B4_E2F3,
        data2: 0xBA21,
        data3: 0x4773,
        data4: [0x8D, 0xBA, 0x33, 0x5E, 0xC9, 0x46, 0xEB, 0x8B],
    };
    const IID_I_FILE_SAVE_DIALOG: Guid = Guid {
        data1: 0x84BC_CD23,
        data2: 0x5FDE,
        data3: 0x4CDB,
        data4: [0xAE, 0xA4, 0xAF, 0x64, 0xB8, 0x3D, 0x78, 0xAB],
    };
    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const CLSCTX_INPROC_SERVER: u32 = 0x1;
    const FOS_PICKFOLDERS: u32 = 0x20;
    const FOS_FORCEFILESYSTEM: u32 = 0x40;
    const SIGDN_FILESYSPATH: u32 = 0x8005_8000;

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(pv: *mut c_void);
    }

    unsafe fn vtbl_fn(obj: *mut c_void, index: usize) -> *const c_void {
        unsafe {
            let vtbl = *(obj as *const *const *const c_void);
            *vtbl.add(index)
        }
    }

    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(vtbl_fn(obj, 2));
                release(obj);
            }
        }
    }

    /// Opens the modern Windows File Explorer folder picker (`IFileOpenDialog` + `FOS_PICKFOLDERS`),
    /// identical to VS Code's "Open Folder..." dialog. Zero extra crates.
    pub fn pick_folder(title: &str) -> Option<std::path::PathBuf> {
        file_dialog(title, false, true, None)
    }

    /// Shows the native Explorer open/save dialog (IFileOpenDialog / IFileSaveDialog).
    pub fn file_dialog(
        title: &str,
        save: bool,
        folders: bool,
        default_name: Option<&str>,
    ) -> Option<std::path::PathBuf> {
        let mut wide_title: Vec<u16> = title.encode_utf16().collect();
        wide_title.push(0);
        unsafe {
            let _ = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
            let mut dialog: *mut c_void = std::ptr::null_mut();
            let hr = CoCreateInstance(
                if save { &CLSID_FILE_SAVE_DIALOG } else { &CLSID_FILE_OPEN_DIALOG },
                std::ptr::null_mut(),
                CLSCTX_INPROC_SERVER,
                if save { &IID_I_FILE_SAVE_DIALOG } else { &IID_I_FILE_OPEN_DIALOG },
                &mut dialog,
            );
            if hr < 0 || dialog.is_null() {
                return None;
            }

            // GetOptions (10) & SetOptions (9)
            let get_opts: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(vtbl_fn(dialog, 10));
            let set_opts: unsafe extern "system" fn(*mut c_void, u32) -> i32 =
                std::mem::transmute(vtbl_fn(dialog, 9));
            let mut opts: u32 = 0;
            let _ = get_opts(dialog, &mut opts);
            let pick = if folders { FOS_PICKFOLDERS } else { 0 };
            let _ = set_opts(dialog, opts | pick | FOS_FORCEFILESYSTEM);
            if let Some(name) = default_name {
                // SetFileName (15)
                let mut wide_name: Vec<u16> = name.encode_utf16().collect();
                wide_name.push(0);
                let set_name: unsafe extern "system" fn(*mut c_void, *const u16) -> i32 =
                    std::mem::transmute(vtbl_fn(dialog, 15));
                let _ = set_name(dialog, wide_name.as_ptr());
            }

            // SetTitle (17)
            let set_title: unsafe extern "system" fn(*mut c_void, *const u16) -> i32 =
                std::mem::transmute(vtbl_fn(dialog, 17));
            let _ = set_title(dialog, wide_title.as_ptr());

            // Show (3)
            let show: unsafe extern "system" fn(*mut c_void, Hwnd) -> i32 =
                std::mem::transmute(vtbl_fn(dialog, 3));
            let show_hr = show(dialog, GetActiveWindow());
            if show_hr < 0 {
                com_release(dialog);
                return None;
            }

            // GetResult (20)
            let get_result: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(vtbl_fn(dialog, 20));
            let mut item: *mut c_void = std::ptr::null_mut();
            let res_hr = get_result(dialog, &mut item);
            if res_hr < 0 || item.is_null() {
                com_release(dialog);
                return None;
            }

            // IShellItem::GetDisplayName (5)
            let get_name: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32 =
                std::mem::transmute(vtbl_fn(item, 5));
            let mut raw_path: *mut u16 = std::ptr::null_mut();
            let name_hr = get_name(item, SIGDN_FILESYSPATH, &mut raw_path);
            let result = if name_hr >= 0 && !raw_path.is_null() {
                let mut len = 0usize;
                while *raw_path.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(raw_path, len);
                let s = String::from_utf16_lossy(slice);
                CoTaskMemFree(raw_path.cast::<c_void>());
                if s.is_empty() {
                    None
                } else {
                    Some(std::path::PathBuf::from(s))
                }
            } else {
                None
            };

            com_release(item);
            com_release(dialog);
            result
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

#[cfg(windows)]
pub fn pick_file(title: &str) -> Option<std::path::PathBuf> {
    imp::file_dialog(title, false, false, None)
}

#[cfg(windows)]
pub fn save_file_dialog(title: &str, default_name: &str) -> Option<std::path::PathBuf> {
    imp::file_dialog(title, true, false, Some(default_name))
}

#[cfg(not(windows))]
pub fn pick_file(_title: &str) -> Option<std::path::PathBuf> {
    None
}

#[cfg(not(windows))]
pub fn save_file_dialog(_title: &str, _default_name: &str) -> Option<std::path::PathBuf> {
    None
}

#[cfg(not(windows))]
pub fn install(_window_title: &str) {}

#[cfg(not(windows))]
pub fn update_max_button_rect(_rect: Rect, _pixels_per_point: f32) {}

#[cfg(not(windows))]
pub fn pick_folder(_title: &str) -> Option<std::path::PathBuf> {
    None
}
