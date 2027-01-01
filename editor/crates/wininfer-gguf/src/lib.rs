//! Read-only GGUF file parser.

pub mod gguf;
pub mod mmap;

pub use gguf::{GgmlType, GgufModelSet, TensorInfo, GGUF_MAGIC};
pub use mmap::ReadOnlyMmap;
