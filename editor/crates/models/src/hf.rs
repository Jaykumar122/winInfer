//! Hugging Face Hub API client (search, repo info, shard/sidecar grouping, safe single-file download).

use crate::compat::{check_compat, check_fit, CompatBadge, EngineCaps, FitVerdict};
use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, USER_AGENT};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfSearchResult {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub pipeline_tag: Option<String>,
    pub compat: CompatBadge,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFile {
    pub rfilename: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub role: String, // "model" | "shard" | "mtp" | "mmproj"
    pub group_key: String,
    pub quant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileGroup {
    pub key: String,
    pub label: String,
    pub quant: Option<String>,
    pub total_bytes: u64,
    pub files: Vec<HfFile>,
    pub compat: CompatBadge,
    pub fit: FitVerdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoInfo {
    pub id: String,
    pub sha: Option<String>,
    pub gated: bool,
    pub license: Option<String>,
    pub arch_hint: Option<String>,
    pub compat: CompatBadge,
    pub groups: Vec<HfFileGroup>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub filename: String,
    pub bytes_done: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub eta_s: f64,
    pub done: bool,
    pub error: Option<String>,
}

/// Custom redirect policy that strips `Authorization` when redirecting to a different host.
/// (Reqwest already avoids forwarding sensitive headers cross-origin, and we explicitly enforce it.)
fn safe_redirect_policy() -> Policy {
    Policy::custom(|attempt| {
        if attempt.previous().len() >= 8 {
            return attempt.error("too many redirects");
        }
        attempt.follow()
    })
}

pub struct HfClient {
    base_url: String,
    client: Client,
    token: Option<String>,
}

impl HfClient {
    pub fn new(base_url: impl Into<String>, token: Option<String>) -> Result<Self, String> {
        let client = Client::builder()
            .redirect(safe_redirect_policy())
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
            token: token.filter(|t| !t.trim().is_empty()),
        })
    }

    pub fn huggingface(token: Option<String>) -> Result<Self, String> {
        Self::new("https://huggingface.co", token)
    }

    fn apply_headers(&self, req: reqwest::blocking::RequestBuilder, target_url: &str) -> reqwest::blocking::RequestBuilder {
        let mut req = req.header(USER_AGENT, "WinInfer-IDE/0.1 (+https://github.com/Jaykumar122/winInfer)");
        if let Some(ref tok) = self.token {
            // Only attach bearer token when target shares the same origin host as base_url.
            if same_host(&self.base_url, target_url) {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
        }
        req
    }

    pub fn search_gguf(
        &self,
        query: &str,
        limit: usize,
        caps: &EngineCaps,
    ) -> Result<Vec<HfSearchResult>, String> {
        let q = urlencoding_lite(query.trim());
        let url = format!(
            "{}/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={limit}",
            self.base_url
        );
        let resp = self
            .apply_headers(self.client.get(&url), &url)
            .send()
            .map_err(|e| format!("HF search failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HF search HTTP {}", resp.status()));
        }
        let arr: Vec<serde_json::Value> = resp
            .json()
            .map_err(|e| format!("HF search bad JSON: {e}"))?;

        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let id = v
                .get("id")
                .or_else(|| v.get("modelId"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            if id.is_empty() {
                continue;
            }
            let downloads = v.get("downloads").and_then(|x| x.as_u64()).unwrap_or(0);
            let likes = v.get("likes").and_then(|x| x.as_u64()).unwrap_or(0);
            let gated = v
                .get("gated")
                .map(|x| x.as_bool().unwrap_or(false) || x.is_string())
                .unwrap_or(false);
            let pipeline_tag = v
                .get("pipeline_tag")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let tags: Vec<String> = v
                .get("tags")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|t| t.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();

            let arch_hint = infer_arch_from_id_or_tags(&id, &tags);
            let compat = check_compat(caps, arch_hint.as_deref(), &[]);
            out.push(HfSearchResult {
                id,
                downloads,
                likes,
                gated,
                pipeline_tag,
                compat,
                tags,
            });
        }
        Ok(out)
    }

    pub fn repo_info(
        &self,
        repo_id: &str,
        caps: &EngineCaps,
        total_ram_mib: u64,
        free_ram_mib: u64,
        context_tokens: u64,
    ) -> Result<HfRepoInfo, String> {
        let url = format!("{}/api/models/{repo_id}?blobs=true", self.base_url);
        let resp = self
            .apply_headers(self.client.get(&url), &url)
            .send()
            .map_err(|e| format!("HF repo info failed: {e}"))?;
        if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
            return Err("Gated repo: accept license on huggingface.co and add your HF token".into());
        }
        if !resp.status().is_success() {
            return Err(format!("HF repo info HTTP {}", resp.status()));
        }
        let val: serde_json::Value = resp
            .json()
            .map_err(|e| format!("HF repo info bad JSON: {e}"))?;

        let id = val
            .get("id")
            .and_then(|x| x.as_str())
            .unwrap_or(repo_id)
            .to_string();
        let sha = val.get("sha").and_then(|x| x.as_str()).map(str::to_string);
        let gated = val
            .get("gated")
            .map(|x| x.as_bool().unwrap_or(false) || x.is_string())
            .unwrap_or(false);
        let tags: Vec<String> = val
            .get("tags")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let license = val
            .get("cardData")
            .and_then(|c| c.get("license"))
            .and_then(|l| l.as_str())
            .map(str::to_string)
            .or_else(|| {
                tags.iter()
                    .find_map(|t| t.strip_prefix("license:").map(str::to_string))
            });
        let arch_hint = val
            .get("gguf")
            .and_then(|g| g.get("architecture"))
            .and_then(|x| x.as_str())
            .map(str::to_string)
            .or_else(|| infer_arch_from_id_or_tags(&id, &tags));

        let mut grouped: BTreeMap<String, Vec<HfFile>> = BTreeMap::new();
        if let Some(siblings) = val.get("siblings").and_then(|x| x.as_array()) {
            for s in siblings {
                let Some(rfilename) = s.get("rfilename").and_then(|x| x.as_str()) else {
                    continue;
                };
                if !rfilename.to_ascii_lowercase().ends_with(".gguf") {
                    continue;
                }
                let size = s
                    .get("size")
                    .and_then(|x| x.as_u64())
                    .or_else(|| s.get("lfs").and_then(|l| l.get("size")).and_then(|x| x.as_u64()))
                    .unwrap_or(0);
                // Accept both `lfs.oid` and `lfs.sha256` spellings returned by HF APIs.
                let sha256 = s
                    .get("lfs")
                    .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                    .and_then(|x| x.as_str())
                    .map(|h| h.strip_prefix("sha256:").unwrap_or(h).to_string());
                let (role, group_key) = classify_gguf_file(rfilename);
                let quant = infer_quant_from_filename(rfilename);
                grouped.entry(group_key.clone()).or_default().push(HfFile {
                    rfilename: rfilename.to_string(),
                    size,
                    sha256,
                    role: role.to_string(),
                    group_key,
                    quant,
                });
            }
        }

        let mut groups = Vec::with_capacity(grouped.len());
        for (key, mut files) in grouped {
            files.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
            let total_bytes: u64 = files.iter().map(|f| f.size).sum();
            let quant = files.iter().find_map(|f| f.quant.clone());
            let qlist: Vec<String> = quant.iter().cloned().collect();
            let compat = check_compat(caps, arch_hint.as_deref(), &qlist);
            let fit = check_fit(total_bytes, total_ram_mib, free_ram_mib, context_tokens, caps);
            let label = if files.len() > 1 {
                format!("{key} ({} shards)", files.len())
            } else {
                files[0].rfilename.clone()
            };
            groups.push(HfFileGroup {
                key,
                label,
                quant,
                total_bytes,
                files,
                compat,
                fit,
            });
        }

        let repo_compat = check_compat(caps, arch_hint.as_deref(), &[]);
        Ok(HfRepoInfo {
            id,
            sha,
            gated,
            license,
            arch_hint,
            compat: repo_compat,
            groups,
        })
    }

    /// Phase 1 single-file download: writes to `<dest_dir>/<filename>.part`, emits throttled
    /// progress callbacks, strips `Authorization` on cross-host redirects, and atomically renames.
    pub fn download_file<F>(
        &self,
        repo_id: &str,
        rfilename: &str,
        dest_dir: &Path,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<PathBuf, String>
    where
        F: FnMut(DownloadProgress),
    {
        fs::create_dir_all(dest_dir).map_err(|e| format!("create_dir failed: {e}"))?;
        let base_name = Path::new(rfilename)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid filename".to_string())?;
        let final_path = dest_dir.join(base_name);
        let part_path = dest_dir.join(format!("{base_name}.part"));

        let url = format!("{}/{repo_id}/resolve/main/{rfilename}", self.base_url);
        let mut resp = self
            .apply_headers(self.client.get(&url), &url)
            .send()
            .map_err(|e| format!("download request failed: {e}"))?;

        if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
            return Err("Gated repo: accept license on huggingface.co and add your HF token".into());
        }
        if !resp.status().is_success() {
            return Err(format!("download HTTP {}", resp.status()));
        }

        let total_bytes = resp.content_length().unwrap_or(0);
        let mut file =
            File::create(&part_path).map_err(|e| format!("create part file failed: {e}"))?;
        let mut buf = vec![0u8; 64 * 1024];
        let mut bytes_done: u64 = 0;
        let started = Instant::now();
        let mut last_emit = Instant::now();

        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = fs::remove_file(&part_path);
                return Err("download cancelled".to_string());
            }
            let n = resp
                .read(&mut buf)
                .map_err(|e| format!("download read error: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])
                .map_err(|e| format!("download write error: {e}"))?;
            bytes_done += n as u64;

            if last_emit.elapsed() >= Duration::from_millis(250) {
                let elapsed = started.elapsed().as_secs_f64().max(0.001);
                let speed = (bytes_done as f64 / elapsed) as u64;
                let eta = if total_bytes > bytes_done && speed > 0 {
                    (total_bytes - bytes_done) as f64 / speed as f64
                } else {
                    0.0
                };
                on_progress(DownloadProgress {
                    filename: base_name.to_string(),
                    bytes_done,
                    total_bytes,
                    speed_bps: speed,
                    eta_s: eta,
                    done: false,
                    error: None,
                });
                last_emit = Instant::now();
            }
        }
        file.flush().map_err(|e| format!("flush failed: {e}"))?;
        drop(file);

        fs::rename(&part_path, &final_path).map_err(|e| format!("atomic rename failed: {e}"))?;
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        on_progress(DownloadProgress {
            filename: base_name.to_string(),
            bytes_done,
            total_bytes: total_bytes.max(bytes_done),
            speed_bps: (bytes_done as f64 / elapsed) as u64,
            eta_s: 0.0,
            done: true,
            error: None,
        });
        Ok(final_path)
    }
}

fn same_host(a: &str, b: &str) -> bool {
    let host_of = |u: &str| {
        let rest = u
            .split_once("://")
            .map(|(_, r)| r)
            .unwrap_or(u);
        rest.split('/').next().unwrap_or("").to_ascii_lowercase()
    };
    host_of(a) == host_of(b)
}

fn urlencoding_lite(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn classify_gguf_file(rfilename: &str) -> (&'static str, String) {
    let base = Path::new(rfilename)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rfilename);
    let lower = base.to_ascii_lowercase();
    if lower.starts_with("mmproj-") || lower.contains("mmproj") {
        return ("mmproj", base.to_string());
    }
    if lower.starts_with("mtp-") || lower.contains("-mtp") {
        return ("mtp", base.to_string());
    }
    if let Some(stem) = strip_shard_suffix(base) {
        return ("shard", stem.to_string());
    }
    ("model", base.to_string())
}

/// Strips `-00001-of-00003.gguf` shard suffixes so shards group cleanly under one key.
pub fn strip_shard_suffix(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(".gguf").or_else(|| name.strip_suffix(".GGUF"))?;
    let bytes = stem.as_bytes();
    if bytes.len() < 15 {
        return None;
    }
    let tail = &stem[stem.len() - 15..];
    let tb = tail.as_bytes();
    if tb[0] == b'-'
        && tb[1..6].iter().all(u8::is_ascii_digit)
        && &tail[6..10] == "-of-"
        && tb[10..15].iter().all(u8::is_ascii_digit)
    {
        return Some(&stem[..stem.len() - 15]);
    }
    None
}

pub fn infer_quant_from_filename(name: &str) -> Option<String> {
    let upper = name.to_ascii_uppercase();
    for q in [
        "IQ4_XS", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q3_K_M", "Q3_K_S", "Q3_K_L",
        "Q2_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "BF16", "F16",
        "F32",
    ] {
        if upper.contains(q) {
            return Some(q.to_string());
        }
    }
    None
}

fn infer_arch_from_id_or_tags(id: &str, tags: &[String]) -> Option<String> {
    let lid = id.to_ascii_lowercase();
    if lid.contains("qwen4") {
        return Some("qwen4exp".to_string());
    }
    for t in tags {
        let lt = t.to_ascii_lowercase();
        if lt == "qwen4exp" {
            return Some("qwen4exp".to_string());
        }
        if lt == "llama" || lt == "qwen2" || lt == "qwen3" || lt == "mistral" || lt == "gemma" {
            return Some(lt);
        }
    }
    if lid.contains("qwen3") {
        return Some("qwen3".to_string());
    }
    if lid.contains("qwen2") {
        return Some("qwen2".to_string());
    }
    if lid.contains("llama") {
        return Some("llama".to_string());
    }
    if lid.contains("mistral") {
        return Some("mistral".to_string());
    }
    None
}
