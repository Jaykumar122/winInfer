//! Zero-copy Win32 read-only memory mapping for multi-gigabyte GGUF shards.
//! Uses only kernel32 FFI — zero external crate dependencies.

use std::ffi::OsStr;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut std::ffi::c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void;

    fn GetFileSizeEx(h_file: *mut std::ffi::c_void, lp_file_size: *mut i64) -> i32;

    fn CreateFileMappingW(
        h_file: *mut std::ffi::c_void,
        lp_attributes: *mut std::ffi::c_void,
        fl_protect: u32,
        dw_max_size_high: u32,
        dw_max_size_low: u32,
        lp_name: *const u16,
    ) -> *mut std::ffi::c_void;

    fn MapViewOfFile(
        h_file_mapping_object: *mut std::ffi::c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *mut std::ffi::c_void;

    fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
    fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
}

const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const OPEN_EXISTING: u32 = 3;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const PAGE_READONLY: u32 = 0x02;
const FILE_MAP_READ: u32 = 0x0004;
const INVALID_HANDLE_VALUE: *mut std::ffi::c_void = (-1isize) as *mut std::ffi::c_void;

pub struct ReadOnlyMmap {
    file: *mut std::ffi::c_void,
    mapping: *mut std::ffi::c_void,
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let wide: Vec<u16> = OsStr::new(path.as_ref())
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        unsafe {
            let file = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            );
            if file == INVALID_HANDLE_VALUE || file.is_null() {
                return Err(io::Error::last_os_error());
            }

            let mut size: i64 = 0;
            if GetFileSizeEx(file, &mut size) == 0 {
                let err = io::Error::last_os_error();
                CloseHandle(file);
                return Err(err);
            }
            if size <= 0 {
                CloseHandle(file);
                return Err(io::Error::new(io::ErrorKind::InvalidData, "empty file"));
            }

            let mapping = CreateFileMappingW(
                file,
                ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                ptr::null(),
            );
            if mapping.is_null() {
                let err = io::Error::last_os_error();
                CloseHandle(file);
                return Err(err);
            }

            let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) as *const u8;
            if ptr.is_null() {
                let err = io::Error::last_os_error();
                CloseHandle(mapping);
                CloseHandle(file);
                return Err(err);
            }

            Ok(Self {
                file,
                mapping,
                ptr,
                len: size as usize,
            })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            }
            if !self.mapping.is_null() {
                CloseHandle(self.mapping);
            }
            if !self.file.is_null() && self.file != INVALID_HANDLE_VALUE {
                CloseHandle(self.file);
            }
        }
    }
}
