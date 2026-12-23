//! Zero-copy GGUF v2/v3 parser supporting multi-shard Qwen4-35B-A3B models.

use crate::mmap::ReadOnlyMmap;
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    Unknown = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            _ => Self::Unknown,
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4_NL => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_K => 256,
            Self::IQ2_XXS | Self::IQ2_XS | Self::IQ3_XXS | Self::IQ1_S | Self::IQ3_S | Self::IQ2_S | Self::IQ4_XS | Self::IQ1_M => 256,
            Self::Unknown => 1,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::Unknown => 0,
        }
    }

    pub fn tensor_bytes(self, elem_count: u64) -> u64 {
        let bs = self.block_size() as u64;
        let ts = self.type_size() as u64;
        if bs == 0 || ts == 0 {
            0
        } else {
            (elem_count / bs) * ts
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
    pub data_start: usize,
    pub byte_size: usize,
    pub shard_idx: usize,
}

impl TensorInfo {
    pub fn elem_count(&self) -> u64 {
        self.dims.iter().copied().product::<u64>()
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "overflow"))?;
        if end > self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> io::Result<String> {
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_owned())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8"))
    }

    fn skip_value(&mut self, vtype: u32) -> io::Result<()> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4..=6 => {
                self.read_bytes(4)?;
            }
            10..=12 => {
                self.read_bytes(8)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown gguf value type {vtype}"),
                ));
            }
        }
        Ok(())
    }
}

pub struct GgufModelSet {
    pub shards: Vec<ReadOnlyMmap>,
    pub tensors: HashMap<String, TensorInfo>,
    pub version: u32,
    pub total_bytes: u64,
    pub arch: String,
    pub kv_u64: HashMap<String, u64>,
}

impl GgufModelSet {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> io::Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        let mut kv_u64 = HashMap::new();
        let mut arch = String::new();
        let mut version = 0u32;
        let mut total_bytes = 0u64;

        for (shard_idx, path) in paths.iter().enumerate() {
            let mm = ReadOnlyMmap::open(path)?;
            total_bytes += mm.len() as u64;
            let data = mm.as_slice();
            let mut cur = Cursor::new(data);

            let magic = cur.read_u32()?;
            if magic != GGUF_MAGIC {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad GGUF magic"));
            }
            let ver = cur.read_u32()?;
            if !(2..=3).contains(&ver) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported GGUF version {ver}"),
                ));
            }
            version = ver;

            let n_tensors = cur.read_u64()? as usize;
            let n_kv = cur.read_u64()? as usize;
            let mut alignment = 32usize;

            for _ in 0..n_kv {
                let key = cur.read_str()?;
                let vtype = cur.read_u32()?;
                if key == "general.alignment" && vtype == 4 {
                    alignment = cur.read_u32()? as usize;
                } else if key == "general.architecture" && vtype == 8 {
                    arch = cur.read_str()?;
                } else if vtype == 4 {
                    let v = cur.read_u32()? as u64;
                    kv_u64.insert(key, v);
                } else if vtype == 10 {
                    let v = cur.read_u64()?;
                    kv_u64.insert(key, v);
                } else {
                    cur.skip_value(vtype)?;
                }
            }

            let mut shard_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.read_str()?;
                let n_dims = cur.read_u32()? as usize;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    dims.push(cur.read_u64()?);
                }
                let dtype = GgmlType::from_u32(cur.read_u32()?);
                let offset = cur.read_u64()?;
                shard_tensors.push((name, dims, dtype, offset));
            }

            let aligned_base = (cur.pos + alignment - 1) & !(alignment - 1);
            for (name, dims, dtype, offset) in shard_tensors {
                let elems: u64 = dims.iter().copied().product();
                let byte_size = dtype.tensor_bytes(elems) as usize;
                let data_start = aligned_base + offset as usize;
                let info = TensorInfo {
                    name: name.clone(),
                    dims,
                    dtype,
                    offset,
                    data_start,
                    byte_size,
                    shard_idx,
                };
                tensors.insert(name, info);
            }

            shards.push(mm);
        }

        // Touch read_u8 to avoid dead_code warning if skipped
        let _ = Cursor::read_u8;

        Ok(Self {
            shards,
            tensors,
            version,
            total_bytes,
            arch,
            kv_u64,
        })
    }

    #[inline]
    pub fn tensor_bytes<'a>(&'a self, info: &TensorInfo) -> &'a [u8] {
        let base = self.shards[info.shard_idx].as_slice();
        &base[info.data_start..info.data_start + info.byte_size]
    }
}
