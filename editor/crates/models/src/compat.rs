//! Engine capability parsing, architecture/quant compatibility badges, and fit verdicts.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// JSON returned by `wininfer_cli caps`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCaps {
    pub engine_version: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub tensor_types_by_role: BTreeMap<String, Vec<String>>,
    #[serde(default = "default_max_ctx")]
    pub max_context: u64,
    #[serde(default)]
    pub vram_tier_mib: u64,
    #[serde(default = "default_kv_bytes")]
    pub kv_bytes_per_token_fp32: u64,
    #[serde(default)]
    pub features: Vec<String>,
}

fn default_max_ctx() -> u64 {
    16384
}

fn default_kv_bytes() -> u64 {
    40960
}

impl Default for EngineCaps {
    fn default() -> Self {
        Self {
            engine_version: "0.1.0".to_string(),
            architectures: vec!["qwen4exp".to_string()],
            tensor_types_by_role: BTreeMap::new(),
            max_context: 16384,
            vram_tier_mib: 2560,
            kv_bytes_per_token_fp32: 40960,
            features: vec!["serve_ndjson".to_string()],
        }
    }
}

impl EngineCaps {
    pub fn from_json(s: &str) -> Result<Self, String> {
        serde_json::from_str(s.trim()).map_err(|e| format!("bad caps JSON: {e}"))
    }

    pub fn supports_arch(&self, arch: &str) -> bool {
        let a = arch.trim().to_ascii_lowercase();
        self.architectures
            .iter()
            .any(|x| x.eq_ignore_ascii_case(&a))
    }

    pub fn supports_quant(&self, quant: &str) -> bool {
        if self.tensor_types_by_role.is_empty() {
            return true;
        }
        let q = quant.trim().to_ascii_uppercase();
        if q.is_empty() || q == "UNKNOWN" {
            return true;
        }
        // Normalize composite labels like "UD-Q4_K_XL", "Q4_K_M", or "Q3_K_XXS" -> "Q4_K" / "Q3_K".
        let stripped = q.strip_prefix("UD-").or_else(|| q.strip_prefix("UD_")).unwrap_or(&q);
        let base = stripped
            .strip_suffix("_XXS")
            .or_else(|| stripped.strip_suffix("_XS"))
            .or_else(|| stripped.strip_suffix("_XL"))
            .or_else(|| stripped.strip_suffix("_M"))
            .or_else(|| stripped.strip_suffix("_S"))
            .or_else(|| stripped.strip_suffix("_L"))
            .unwrap_or(stripped);
        self.tensor_types_by_role
            .values()
            .any(|list| {
                list.iter().any(|t| {
                    t.eq_ignore_ascii_case(base)
                        || t.eq_ignore_ascii_case(stripped)
                        || t.eq_ignore_ascii_case(&q)
                })
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatBadge {
    Compatible,
    Partial,
    Unsupported,
    Unknown,
}

impl CompatBadge {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compatible => "Compatible",
            Self::Partial => "Partial",
            Self::Unsupported => "Unsupported",
            Self::Unknown => "Check arch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    Fits,
    Tight,
    WontFit,
}

impl FitVerdict {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fits => "Fits",
            Self::Tight => "Tight",
            Self::WontFit => "Won't fit",
        }
    }
}

/// Evaluate whether a model architecture & quant set can run on the custom engine.
pub fn check_compat(caps: &EngineCaps, arch: Option<&str>, quants: &[String]) -> CompatBadge {
    let Some(a) = arch else {
        return CompatBadge::Unknown;
    };
    if a.trim().is_empty() || a.eq_ignore_ascii_case("unknown") {
        return CompatBadge::Unknown;
    }
    if !caps.supports_arch(a) {
        return CompatBadge::Unsupported;
    }
    if quants.is_empty() {
        return CompatBadge::Compatible;
    }
    let all_ok = quants.iter().all(|q| caps.supports_quant(q));
    if all_ok {
        CompatBadge::Compatible
    } else {
        CompatBadge::Partial
    }
}

/// Compute hardware fit verdict from file bytes, free system RAM, chosen context length, and KV bytes/token.
pub fn check_fit(
    file_bytes: u64,
    total_ram_mib: u64,
    free_ram_mib: u64,
    context_tokens: u64,
    caps: &EngineCaps,
) -> FitVerdict {
    let file_mib = file_bytes / (1024 * 1024);
    let kv_mib = (context_tokens.saturating_mul(caps.kv_bytes_per_token_fp32)) / (1024 * 1024);
    let overhead_mib = 1024;
    let needed_mib = file_mib.saturating_add(kv_mib).saturating_add(overhead_mib);

    // Note: Qwen4-35B-A3B Q4_K_M is ~31.3 GiB on disk but only ~21–22 GiB resident via mmap.
    // Compare against total RAM with a generous mmap ceiling while warning when free RAM is tight.
    let usable_total_mib = total_ram_mib.saturating_sub(2048);
    if total_ram_mib > 0 && file_mib > total_ram_mib.saturating_mul(115) / 100 {
        return FitVerdict::WontFit;
    }
    if free_ram_mib > 0 && needed_mib <= free_ram_mib.saturating_sub(2048) {
        return FitVerdict::Fits;
    }
    if total_ram_mib > 0 && (needed_mib <= usable_total_mib || file_mib <= total_ram_mib) {
        return FitVerdict::Tight;
    }
    FitVerdict::WontFit
}
