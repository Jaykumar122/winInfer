//! Read-only GGUF inspector crate copied from `rust_backend` (untouched).

pub mod gguf;
pub mod mmap;

pub use gguf::{GgmlType, GgufModelSet, TensorInfo, GGUF_MAGIC};
pub use mmap::ReadOnlyMmap;
