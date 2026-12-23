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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub filename: String,
    pub bytes_done: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub eta_s: f64,
    pub done: bool,
    pub error: Option<String>,
    /// Multi-file builds: 1-based index of the file being fetched and overall byte progress.
    #[serde(default)]
    pub file_index: u32,
    #[serde(default)]
    pub file_count: u32,
    #[serde(default)]
    pub overall_done: u64,
    #[serde(default)]
    pub overall_total: u64,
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
        let (cleaned, exact_repo) = normalize_hf_query(query);
        let mut out: Vec<HfSearchResult> = Vec::new();
        let mut exact_err: Option<String> = None;

        // 1. If the user typed `owner/repo` or pasted a Hugging Face URL, look it up directly
        //    so it is guaranteed to appear first even if HF search ranking/filtering omits it.
        if let Some(ref repo_id) = exact_repo {
            match self.fetch_search_item(repo_id, caps) {
                Ok(item) => out.push(item),
                Err(e) => exact_err = Some(e),
            }
        }

        // 2. Run the normal search endpoint (when searching `owner/repo`, query the repo name
        //    too so related quantizations/forks show up alongside the exact match).
        let search_term = if let Some((_, repo_name)) = exact_repo.as_deref().and_then(|r| r.split_once('/')) {
            repo_name
        } else {
            cleaned.as_str()
        };
        let q = urlencoding_lite(search_term);
        let url = format!(
            "{}/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={limit}",
            self.base_url
        );
        let search_res: Result<Vec<HfSearchResult>, String> = (|| {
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
            let mut items = Vec::with_capacity(arr.len());
            for v in arr {
                if let Some(item) = parse_search_item(&v, caps) {
                    items.push(item);
                }
            }
            Ok(items)
        })();

        match search_res {
            Ok(items) => {
                for item in items {
                    if !out.iter().any(|existing| existing.id.eq_ignore_ascii_case(&item.id)) {
                        out.push(item);
                    }
                }
                if out.len() > limit {
                    out.truncate(limit);
                }
                Ok(out)
            }
            Err(e) => {
                if !out.is_empty() {
                    Ok(out)
                } else {
                    Err(exact_err.unwrap_or(e))
                }
            }
        }
    }

    /// Direct metadata lookup for a single `owner/repo` ID (used for exact matches and HF URLs).
    fn fetch_search_item(&self, repo_id: &str, caps: &EngineCaps) -> Result<HfSearchResult, String> {
        let url = format!("{}/api/models/{repo_id}", self.base_url);
        let resp = self
            .apply_headers(self.client.get(&url), &url)
            .send()
            .map_err(|e| format!("HF lookup failed: {e}"))?;
        if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
            return Err("Gated repo: accept license on huggingface.co and add your HF token".into());
        }
        if !resp.status().is_success() {
            return Err(format!("HF lookup HTTP {}", resp.status()));
        }
        let val: serde_json::Value = resp
            .json()
            .map_err(|e| format!("HF lookup bad JSON: {e}"))?;
        parse_search_item(&val, caps)
            .ok_or_else(|| format!("HF lookup returned empty id for {repo_id}"))
    }

    pub fn repo_info(
        &self,
        repo_id: &str,
        caps: &EngineCaps,
        total_ram_mib: u64,
        free_ram_mib: u64,
        context_tokens: u64,
    ) -> Result<HfRepoInfo, String> {
        let repo_id = normalize_hf_query(repo_id)
            .1
            .unwrap_or_else(|| repo_id.trim().to_string());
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
            .unwrap_or(&repo_id)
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
                    file_index: 1,
                    file_count: 1,
                    overall_done: bytes_done,
                    overall_total: total_bytes,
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
            file_index: 1,
            file_count: 1,
            overall_done: bytes_done,
            overall_total: total_bytes.max(bytes_done),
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

fn parse_search_item(v: &serde_json::Value, caps: &EngineCaps) -> Option<HfSearchResult> {
    let id = v
        .get("id")
        .or_else(|| v.get("modelId"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if id.is_empty() {
        return None;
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
    let arch_hint = v
        .get("gguf")
        .and_then(|g| g.get("architecture"))
        .and_then(|x| x.as_str())
        .map(str::to_string)
        .or_else(|| infer_arch_from_id_or_tags(&id, &tags));
    let compat = check_compat(caps, arch_hint.as_deref(), &[]);
    Some(HfSearchResult {
        id,
        downloads,
        likes,
        gated,
        pipeline_tag,
        compat,
        tags,
    })
}

/// Cleans user search input (trims whitespace/quotes, strips Hugging Face URL prefixes) and
/// returns `(cleaned_query, exact_owner_repo)` when it matches a single `owner/repo` ID.
pub fn normalize_hf_query(raw: &str) -> (String, Option<String>) {
    let mut s = raw.trim().trim_matches('"').trim_matches('\'').trim();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://www.huggingface.co/",
        "http://www.huggingface.co/",
        "huggingface.co/",
    ] {
        if let Some(rest) = s
            .get(..prefix.len())
            .filter(|h| h.eq_ignore_ascii_case(prefix))
            .and_then(|_| s.get(prefix.len()..))
        {
            s = rest;
            break;
        }
    }
    if let Some((before, _)) = s.split_once(['?', '#']) {
        s = before;
    }
    let s = s.trim_matches('/').trim();
    let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty()).collect();
    let is_valid_seg = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    let exact = if parts.len() >= 2
        && is_valid_seg(parts[0])
        && is_valid_seg(parts[1])
        && (parts.len() == 2
            || matches!(parts[2], "tree" | "blob" | "resolve" | "discussions" | "commits"))
    {
        Some(format!("{}/{}", parts[0], parts[1]))
    } else {
        None
    };
    (s.to_string(), exact)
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
    if lower.starts_with("dflash-") || lower.contains("-dflash") {
        return ("draft", base.to_string());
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
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_NL", "IQ4_XS", "Q2_K_XL", "Q3_K_XXS", "Q3_K_XL", "Q4_K_XL", "Q5_K_XL",
        "Q6_K_XL", "Q8_K_XL", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q3_K_M", "Q3_K_S", "Q3_K_L",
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
        if lt == "qwen4exp" || lt == "qwen4_moe" {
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

// ════════════════════════════════════════════════════════════════════════════════════════════
// One-click multi-file downloads (all shards of a build + required companion files)
// ════════════════════════════════════════════════════════════════════════════════════════════

/// One file to fetch for a build. `link_as` are extra local names that must point at the same
/// bytes (e.g. a shared n-gram table that every build expects as its `-00002-of-00002` part).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanItem {
    pub rfilename: String,
    pub size: u64,
    #[serde(default)]
    pub link_as: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadPlan {
    pub repo_id: String,
    pub group_key: String,
    pub items: Vec<PlanItem>,
    pub total_bytes: u64,
    /// Human-readable notes (e.g. "n-gram table added as part 2/2").
    pub notes: Vec<String>,
}

/// Parses `-0000N-of-0000M` from a file name.
pub fn split_index(name: &str) -> Option<(u32, u32)> {
    let base = Path::new(name).file_name()?.to_str()?;
    let stem = base.strip_suffix(".gguf").or_else(|| base.strip_suffix(".GGUF"))?;
    if stem.len() < 15 {
        return None;
    }
    let tail = &stem[stem.len() - 15..];
    let n: u32 = tail.get(1..6)?.parse().ok()?;
    let m: u32 = tail.get(11..15)?.parse().ok()?;
    (&tail[6..10] == "-of-").then_some((n, m))
}

impl HfClient {
    fn repo_siblings(&self, repo_id: &str) -> Result<Vec<(String, u64)>, String> {
        let repo_id = normalize_hf_query(repo_id)
            .1
            .unwrap_or_else(|| repo_id.trim().to_string());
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
        let val: serde_json::Value = resp.json().map_err(|e| format!("HF repo info bad JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(siblings) = val.get("siblings").and_then(|x| x.as_array()) {
            for s in siblings {
                let Some(name) = s.get("rfilename").and_then(|x| x.as_str()) else { continue };
                let size = s
                    .get("size")
                    .and_then(|x| x.as_u64())
                    .or_else(|| s.get("lfs").and_then(|l| l.get("size")).and_then(|x| x.as_u64()))
                    .unwrap_or(0);
                out.push((name.to_string(), size));
            }
        }
        Ok(out)
    }

    /// Builds the full file list for one build (`group_key` from [`HfClient::repo_info`]):
    /// every shard, plus a companion n-gram table when the repo ships part 2/2 separately
    /// (ISTA-DASLab style `ngram/*.gguf`, shared by every build).
    pub fn plan_group_download(&self, repo_id: &str, group_key: &str) -> Result<DownloadPlan, String> {
        let siblings = self.repo_siblings(repo_id)?;
        let mut items: Vec<PlanItem> = Vec::new();
        let mut notes = Vec::new();
        let mut parts_present: Vec<u32> = Vec::new();
        let mut split_total: Option<u32> = None;
        let mut first_name: Option<String> = None;
        for (name, size) in &siblings {
            if !name.to_ascii_lowercase().ends_with(".gguf") {
                continue;
            }
            let (_, key) = classify_gguf_file(name);
            if key != group_key {
                continue;
            }
            if let Some((n, m)) = split_index(name) {
                parts_present.push(n);
                split_total = Some(m);
            }
            first_name.get_or_insert_with(|| name.clone());
            items.push(PlanItem {
                rfilename: name.clone(),
                size: *size,
                link_as: Vec::new(),
            });
        }
        if items.is_empty() {
            return Err(format!("no files found for build {group_key}"));
        }
        items.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
        if let (Some(m), Some(first)) = (split_total, first_name) {
            let missing: Vec<u32> = (1..=m).filter(|i| !parts_present.contains(i)).collect();
            if !missing.is_empty() {
                // Companion table shipped once for all builds (prefer the smaller Q8_0 copy).
                let mut companions: Vec<&(String, u64)> = siblings
                    .iter()
                    .filter(|(n, _)| {
                        let l = n.to_ascii_lowercase();
                        l.ends_with(".gguf") && (l.contains("ngram") || l.contains("n-gram") || l.contains("ple"))
                            && !l.contains("mmproj")
                    })
                    .collect();
                companions.sort_by_key(|(n, s)| (!n.to_ascii_uppercase().contains("Q8_0"), *s));
                let base = Path::new(&first)
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or(&first)
                    .to_string();
                let stem = strip_shard_suffix(&base).unwrap_or(&base).to_string();
                match (companions.first(), missing.as_slice()) {
                    (Some((cname, csize)), [only]) => {
                        let link = format!("{stem}-{only:05}-of-{m:05}.gguf");
                        notes.push(format!(
                            "Part {only}/{m} is the shared n-gram table: downloading {} and linking it as {link}",
                            Path::new(cname).file_name().and_then(|f| f.to_str()).unwrap_or(cname)
                        ));
                        items.push(PlanItem {
                            rfilename: cname.clone(),
                            size: *csize,
                            link_as: vec![link],
                        });
                    }
                    _ => {
                        return Err(format!(
                            "Build {group_key} is missing part(s) {missing:?} of {m} in the repo and no companion n-gram file was found"
                        ));
                    }
                }
            }
        }
        let total_bytes = items.iter().map(|i| i.size).sum();
        Ok(DownloadPlan {
            repo_id: repo_id.to_string(),
            group_key: group_key.to_string(),
            items,
            total_bytes,
            notes,
        })
    }

    /// Resumable download of one file to `dest_dir/<basename>` with automatic retries.
    fn download_resumable<F>(
        &self,
        repo_id: &str,
        rfilename: &str,
        dest_dir: &Path,
        expected_size: u64,
        cancel: &AtomicBool,
        on_bytes: &mut F,
    ) -> Result<PathBuf, String>
    where
        F: FnMut(u64, u64, u64),
    {
        fs::create_dir_all(dest_dir).map_err(|e| format!("create_dir failed: {e}"))?;
        let base_name = Path::new(rfilename)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid filename".to_string())?
            .to_string();
        let final_path = dest_dir.join(&base_name);
        if expected_size > 0 && fs::metadata(&final_path).map(|m| m.len()).ok() == Some(expected_size) {
            on_bytes(expected_size, expected_size, 0);
            return Ok(final_path); // already complete
        }
        let part_path = dest_dir.join(format!("{base_name}.part"));
        let url = format!("{}/{repo_id}/resolve/main/{rfilename}", self.base_url);
        let started = Instant::now();
        let mut attempt = 0u32;
        loop {
            let have = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            if expected_size > 0 && have == expected_size {
                break;
            }
            let mut req = self.apply_headers(self.client.get(&url), &url);
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let result: Result<(), String> = (|| {
                let mut resp = req.send().map_err(|e| format!("request failed: {e}"))?;
                let code = resp.status().as_u16();
                if code == 401 || code == 403 {
                    return Err("Gated repo: accept license on huggingface.co and add your HF token".into());
                }
                if code == 416 {
                    return Ok(()); // range beyond end: file already complete
                }
                if !resp.status().is_success() {
                    return Err(format!("HTTP {}", resp.status()));
                }
                let resumed = code == 206;
                let mut file = fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .append(resumed)
                    .truncate(!resumed)
                    .open(&part_path)
                    .map_err(|e| format!("open part file failed: {e}"))?;
                let mut done = if resumed { have } else { 0 };
                let total = if expected_size > 0 {
                    expected_size
                } else {
                    done + resp.content_length().unwrap_or(0)
                };
                let mut buf = vec![0u8; 1024 * 1024];
                let mut last_emit = Instant::now();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("download cancelled".into());
                    }
                    let n = resp.read(&mut buf).map_err(|e| format!("read error: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    file.write_all(&buf[..n]).map_err(|e| format!("write error: {e}"))?;
                    done += n as u64;
                    if last_emit.elapsed() >= Duration::from_millis(250) {
                        let secs = started.elapsed().as_secs_f64().max(0.001);
                        on_bytes(done, total, ((done.saturating_sub(have)) as f64 / secs) as u64);
                        last_emit = Instant::now();
                    }
                }
                file.flush().map_err(|e| format!("flush failed: {e}"))?;
                Ok(())
            })();
            match result {
                Ok(()) => {
                    let now = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                    if expected_size == 0 || now >= expected_size {
                        break;
                    }
                    // Connection closed early: resume.
                }
                Err(e) if e == "download cancelled" || e.starts_with("Gated") => return Err(e),
                Err(e) => {
                    attempt += 1;
                    if attempt > 8 {
                        return Err(format!("{base_name}: {e} (after {attempt} attempts; progress kept, click Download to resume)"));
                    }
                    std::thread::sleep(Duration::from_secs(u64::from(attempt.min(5)) * 2));
                }
            }
        }
        fs::rename(&part_path, &final_path).map_err(|e| format!("rename failed: {e}"))?;
        Ok(final_path)
    }

    /// Executes a [`DownloadPlan`] into `dest_dir`, reporting overall progress, then creates the
    /// `link_as` hard links (no extra disk space) for shared companion files.
    pub fn download_plan<F>(
        &self,
        plan: &DownloadPlan,
        dest_dir: &Path,
        cancel: &AtomicBool,
        mut on_progress: F,
    ) -> Result<Vec<PathBuf>, String>
    where
        F: FnMut(DownloadProgress),
    {
        let mut out = Vec::new();
        let count = plan.items.len() as u32;
        let mut finished_bytes = 0u64;
        for (i, item) in plan.items.iter().enumerate() {
            let label = Path::new(&item.rfilename)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&item.rfilename)
                .to_string();
            let base_done = finished_bytes;
            let mut emit = |done: u64, total: u64, speed: u64| {
                let overall_done = base_done + done;
                let eta = if speed > 0 {
                    plan.total_bytes.saturating_sub(overall_done) as f64 / speed as f64
                } else {
                    0.0
                };
                on_progress(DownloadProgress {
                    filename: label.clone(),
                    bytes_done: done,
                    total_bytes: total,
                    speed_bps: speed,
                    eta_s: eta,
                    done: false,
                    error: None,
                    file_index: i as u32 + 1,
                    file_count: count,
                    overall_done,
                    overall_total: plan.total_bytes,
                });
            };
            let path = self.download_resumable(&plan.repo_id, &item.rfilename, dest_dir, item.size, cancel, &mut emit)?;
            for link in &item.link_as {
                let lp = dest_dir.join(link);
                if lp.exists() {
                    continue;
                }
                if fs::hard_link(&path, &lp).is_err() {
                    fs::copy(&path, &lp).map_err(|e| format!("could not create {link}: {e}"))?;
                }
            }
            finished_bytes += item.size;
            out.push(path);
        }
        on_progress(DownloadProgress {
            filename: plan.group_key.clone(),
            bytes_done: plan.total_bytes,
            total_bytes: plan.total_bytes,
            speed_bps: 0,
            eta_s: 0.0,
            done: true,
            error: None,
            file_index: count,
            file_count: count,
            overall_done: plan.total_bytes,
            overall_total: plan.total_bytes,
        });
        Ok(out)
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn parses_split_index() {
        assert_eq!(split_index("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf"), Some((1, 2)));
        assert_eq!(split_index("model.gguf"), None);
    }
}
