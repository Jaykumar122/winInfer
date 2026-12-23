//! Local `D:\WinInfer\models` scanner grouping shards and reading GGUF headers via `wininfer-gguf`.

use crate::compat::{check_compat, check_fit, CompatBadge, EngineCaps, FitVerdict};
use crate::hf::{classify_gguf_file, infer_quant_from_filename};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use wininfer_gguf::GgufModelSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelEntry {
    pub id: String,
    pub display_name: String,
    pub role: String, // "model" | "shard" | "mtp" | "mmproj"
    pub arch: Option<String>,
    pub quants: Vec<String>,
    pub total_bytes: u64,
    pub shards: Vec<String>,
    pub mtp_sidecar: Option<String>,
    pub compat: CompatBadge,
    pub fit: FitVerdict,
    /// Human-readable reason when the model cannot run (unsupported formats, missing shards).
    #[serde(default)]
    pub note: Option<String>,
    /// Bytes that must live in RAM (excludes the SSD-paged n-gram / PLE table).
    #[serde(default)]
    pub resident_bytes: u64,
}

/// Recursively scans `root` for `.gguf` files (ignoring `.part`), groups shards, attaches
/// sibling `mtp-` sidecars when present, reads GGUF header metadata, and evaluates compat/fit.
pub fn scan_local_models(
    root: &Path,
    caps: &EngineCaps,
    total_ram_mib: u64,
    free_ram_mib: u64,
    context_tokens: u64,
) -> Vec<LocalModelEntry> {
    let mut files = Vec::new();
    collect_gguf_files(root, 0, &mut files);
    files.sort();

    // Group by (parent_dir, group_key) so `verified/` and `downloads/` don't collide.
    let mut groups: BTreeMap<(PathBuf, String), Vec<PathBuf>> = BTreeMap::new();
    let mut mtp_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();

    for path in files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let parent = path.parent().unwrap_or(root).to_path_buf();
        let (role, key) = classify_gguf_file(&name);
        if role == "mtp" {
            mtp_by_dir.entry(parent.clone()).or_insert_with(|| path.clone());
        }
        groups.entry((parent, key)).or_default().push(path);
    }

    let mut out = Vec::new();
    for ((parent, key), mut paths) in groups {
        paths.sort();
        let first_name = paths[0]
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&key);
        let (role, _) = classify_gguf_file(first_name);
        // Standalone n-gram (PLE) tables are data files for other builds, not models.
        let role = if first_name.to_ascii_lowercase().contains("-ngram-") { "ngram" } else { role };
        let total_bytes: u64 = paths
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();

        // Read metadata safely via wininfer-gguf (read-only mmap, zero mutation).
        let (arch, quants, embedded_mtp) = inspect_gguf_header(&paths[0], first_name);
        let mut compat = check_compat(caps, arch.as_deref(), &quants);
        let mut note: Option<String> = None;
        // Formats the WinInfer kernels cannot execute make the model unrunnable.
        let unsupported: Vec<&String> = quants.iter().filter(|q| !caps.supports_quant(q)).collect();
        if !unsupported.is_empty() && (role == "model" || role == "shard") {
            compat = CompatBadge::Unsupported;
            note = Some(format!(
                "Uses quantization formats WinInfer cannot run yet: {}. Pick a K-quant build (Q3_K_XL / Q4_K_S / Q4_K_M).",
                unsupported.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
            ));
        }
        // Split GGUFs: every -0000N-of-0000M file must be present.
        if let Some(expected) = split_count_from_name(first_name) {
            if (paths.len() as u32) < expected {
                compat = CompatBadge::Unsupported;
                note = Some(format!(
                    "Incomplete download: {} of {} files present. The missing file is usually the n-gram table (see the repo README).",
                    paths.len(),
                    expected
                ));
            }
        }
        // The n-gram table (per_layer_token_embd) is paged from SSD on demand, so it does not
        // count against RAM.
        let ple_bytes: u64 = paths
            .iter()
            .filter_map(|p| GgufModelSet::open(&[p]).ok())
            .filter_map(|s| s.tensors.get("per_layer_token_embd.weight").map(|t| t.byte_size as u64))
            .sum();
        let resident_bytes = total_bytes.saturating_sub(ple_bytes);
        let fit = check_fit(resident_bytes, total_ram_mib, free_ram_mib, context_tokens, caps);
        let folder_tag = parent
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("models");
        let display_name = if paths.len() > 1 {
            format!("{key} ({folder_tag}, {} shards)", paths.len())
        } else {
            format!("{key} ({folder_tag})")
        };
        let mtp_sidecar = if role == "model" || role == "shard" {
            if embedded_mtp {
                // MTP (nextn) layer lives inside the model file itself (llama.cpp-style GGUF).
                Some(paths[0].to_string_lossy().to_string())
            } else {
                mtp_by_dir
                    .get(&parent)
                    .map(|p| p.to_string_lossy().to_string())
            }
        } else {
            None
        };

        out.push(LocalModelEntry {
            id: format!("{folder_tag}/{key}"),
            display_name,
            role: role.to_string(),
            arch,
            quants,
            total_bytes,
            shards: paths.iter().map(|p| p.to_string_lossy().to_string()).collect(),
            mtp_sidecar,
            compat,
            fit,
            note,
            resident_bytes,
        });
    }
    // Prefer verified primary models first, then sidecars.
    out.sort_by(|a, b| {
        let rank = |e: &LocalModelEntry| -> u8 {
            let role_r = match e.role.as_str() {
                "shard" | "model" => 0,
                "mtp" => 1,
                _ => 2,
            };
            let ver_r = if e.id.starts_with("verified/") { 0 } else { 1 };
            role_r * 2 + ver_r
        };
        rank(a).cmp(&rank(b)).then_with(|| a.display_name.cmp(&b.display_name))
    });
    out
}

fn collect_gguf_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 || !dir.is_dir() {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let path = ent.path();
        if path.is_dir() {
            collect_gguf_files(&path, depth + 1, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

fn inspect_gguf_header(path: &Path, filename: &str) -> (Option<String>, Vec<String>, bool) {
    if let Ok(set) = GgufModelSet::open(&[path]) {
        let arch = (!set.arch.is_empty()).then_some(set.arch);
        let mut qset = BTreeSet::new();
        if let Some(q) = infer_quant_from_filename(filename) {
            qset.insert(q);
        }
        for info in set.tensors.values() {
            let label = format!("{:?}", info.dtype);
            if label != "Unknown" {
                qset.insert(label);
            }
        }
        let embedded_mtp = set
            .kv_u64
            .iter()
            .any(|(k, v)| k.ends_with(".nextn_predict_layers") && *v > 0)
            && set.tensors.keys().any(|k| k.contains(".nextn."));
        return (arch, qset.into_iter().collect(), embedded_mtp);
    }
    let q: Vec<String> = infer_quant_from_filename(filename).into_iter().collect();
    (None, q, false)
}

/// Parses the `M` of `...-0000N-of-0000M.gguf`.
fn split_count_from_name(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    let idx = lower.rfind("-of-")?;
    let digits: String = lower[idx + 4..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok().filter(|n| *n > 1)
}
