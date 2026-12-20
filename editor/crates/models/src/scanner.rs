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
        let total_bytes: u64 = paths
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();

        // Read metadata safely via wininfer-gguf (read-only mmap, zero mutation).
        let (arch, quants) = inspect_gguf_header(&paths[0], first_name);
        let compat = check_compat(caps, arch.as_deref(), &quants);
        let fit = check_fit(total_bytes, total_ram_mib, free_ram_mib, context_tokens, caps);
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
            mtp_by_dir
                .get(&parent)
                .map(|p| p.to_string_lossy().to_string())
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

fn inspect_gguf_header(path: &Path, filename: &str) -> (Option<String>, Vec<String>) {
    if let Ok(set) = GgufModelSet::open(&[path]) {
        let arch = (!set.arch.is_empty()).then_some(set.arch);
        let mut qset = BTreeSet::new();
        if let Some(q) = infer_quant_from_filename(filename) {
            qset.insert(q);
        }
        for info in set.tensors.values().take(64) {
            let label = format!("{:?}", info.dtype);
            if label != "Unknown" {
                qset.insert(label);
            }
        }
        return (arch, qset.into_iter().collect());
    }
    let q: Vec<String> = infer_quant_from_filename(filename).into_iter().collect();
    (None, q)
}
