//! Live Open VSX marketplace client, `.vsix` downloader/extractor, and VS Code `package.json` parser.
//! Uses Windows built-in `curl.exe` and `tar.exe` (zero extra crates, keeps IDE RAM tiny).

use crate::extensions::{ExtCategory, Extension};
use crate::icons::Icon;
use eframe::egui::ColorImage;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn run_hidden(mut cmd: Command) -> Result<std::process::Output, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.output().map_err(|e| format!("spawn failed: {e}"))
}

/// Minimal percent-encoder for Open VSX query parameters.
pub fn url_encode(s: &str) -> String {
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

pub fn format_downloads(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn category_from_vsx_list(cats: &[String]) -> ExtCategory {
    for c in cats {
        let low = c.to_ascii_lowercase();
        if low.contains("theme") {
            return ExtCategory::Themes;
        }
        if low.contains("language") || low.contains("grammar") || low.contains("snippet") {
            return ExtCategory::Languages;
        }
        if low.contains("machine learning") || low.contains("ai") || low.contains("chat") {
            return ExtCategory::AiAgents;
        }
        if low.contains("scm") || low.contains("git") {
            return ExtCategory::Git;
        }
    }
    ExtCategory::Tools
}

pub fn icon_for_category(cat: ExtCategory) -> Icon {
    match cat {
        ExtCategory::Languages => Icon::FileCode,
        ExtCategory::AiAgents => Icon::Sparkles,
        ExtCategory::Themes => Icon::Palette,
        ExtCategory::Git => Icon::GitBranch,
        ExtCategory::Tools => Icon::Blocks,
    }
}

/// Sanitize `<publisher>.<name>` into a safe single directory name.
pub fn safe_ext_dir_name(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Query Open VSX public marketplace API (supports all VS Code extension categories).
pub fn search_open_vsx(query: &str, category: Option<&str>, size: usize) -> Result<Vec<Extension>, String> {
    let mut url = format!(
        "https://open-vsx.org/api/-/search?query={}&size={}",
        url_encode(query.trim()),
        size.clamp(1, 40)
    );
    if let Some(cat) = category {
        let c = cat.trim();
        if !c.is_empty() && !c.eq_ignore_ascii_case("all") {
            url.push_str("&category=");
            url.push_str(&url_encode(c));
        }
    }
    let mut cmd = Command::new("curl.exe");
    cmd.args(["-sSL", "--max-time", "15", "-H", "Accept: application/json", &url]);
    let out = run_hidden(cmd)?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Open VSX request failed: {}", err.trim()));
    }
    let body = String::from_utf8_lossy(&out.stdout);
    parse_search_json(&body)
}

pub fn parse_search_json(raw: &str) -> Result<Vec<Extension>, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("invalid Open VSX JSON: {e}"))?;
    let Some(arr) = v.get("extensions").and_then(|x| x.as_array()) else {
        return Ok(Vec::new());
    };
    let mut results = Vec::new();
    for item in arr {
        let ns = item.get("namespace").and_then(|s| s.as_str()).unwrap_or("");
        let name = item.get("name").and_then(|s| s.as_str()).unwrap_or("");
        if ns.is_empty() || name.is_empty() {
            continue;
        }
        let id = format!("{ns}.{name}");
        let display = item
            .get("displayName")
            .and_then(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(name)
            .to_string();
        let version = item
            .get("version")
            .and_then(|s| s.as_str())
            .unwrap_or("0.0.0")
            .to_string();
        let desc = item
            .get("description")
            .and_then(|s| s.as_str())
            .unwrap_or("VS Code compatible extension from Open VSX")
            .to_string();
        let dl_count = item.get("downloadCount").and_then(|n| n.as_u64()).unwrap_or(0);
        let rating = item
            .get("averageRating")
            .and_then(|r| r.as_f64())
            .map(|r| format!("{r:.1}"))
            .unwrap_or_else(|| "—".to_string());
        let verified = item.get("verified").and_then(|b| b.as_bool()).unwrap_or(false);
        let dl_url = item
            .get("files")
            .and_then(|f| f.get("download"))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string());
        let icon_url = item
            .get("files")
            .and_then(|f| f.get("icon"))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string());
        let cat = guess_category(&id, &display, &desc);
        let mut features = vec!["Open VSX / VS Code compatible (.vsix)".to_string()];
        if verified {
            features.push("Verified publisher".to_string());
        }
        results.push(Extension {
            id,
            name: display,
            publisher: ns.to_string(),
            version: version.clone(),
            category: cat,
            description: desc.clone(),
            long_desc: format!("{desc}\n\nSource: Open VSX Marketplace ({ns}.{name}).\nClick Install to download the .vsix package, extract its manifest/contributions, and manage it inside WinInfer IDE."),
            downloads: format_downloads(dl_count),
            rating,
            builtin: false,
            icon: icon_for_category(cat),
            features,
            changelog: format!("v{version} — Latest release on Open VSX."),
            custom_command: None,
            download_url: dl_url,
            icon_url,
            icon_path: None,
            vsx_dir: None,
            verified,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        });
    }
    Ok(results)
}

fn guess_category(id: &str, name: &str, desc: &str) -> ExtCategory {
    let s = format!("{id} {name} {desc}").to_ascii_lowercase();
    if s.contains("theme") || s.contains("color") || s.contains("icon") {
        ExtCategory::Themes
    } else if s.contains("copilot") || s.contains("ai ") || s.contains("llm") || s.contains("agent") || s.contains("chat") {
        ExtCategory::AiAgents
    } else if s.contains("git") || s.contains("scm") || s.contains("commit") {
        ExtCategory::Git
    } else if s.contains("python")
        || s.contains("rust")
        || s.contains("typescript")
        || s.contains("javascript")
        || s.contains("c++")
        || s.contains("java")
        || s.contains("golang")
        || s.contains("html")
        || s.contains("css")
        || s.contains("json")
        || s.contains("yaml")
        || s.contains("toml")
        || s.contains("markdown")
        || s.contains("syntax")
        || s.contains("snippet")
    {
        ExtCategory::Languages
    } else {
        ExtCategory::Tools
    }
}

/// Download a `.vsix` from `url` and unpack it into `<local_dir>/vsx/<safe_id>/`.
pub fn download_and_install_vsix(
    id: &str,
    url: &str,
    local_dir: &Path,
) -> Result<Extension, String> {
    let vsx_root = local_dir.join("vsx");
    let dl_dir = vsx_root.join("_downloads");
    fs::create_dir_all(&dl_dir).map_err(|e| format!("create download dir failed: {e}"))?;
    let safe = safe_ext_dir_name(id);
    let vsix_path = dl_dir.join(format!("{safe}.vsix"));

    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-sSL",
        "--fail",
        "--max-time",
        "120",
        "-o",
        vsix_path.to_str().ok_or("invalid vsix path")?,
        url,
    ]);
    let out = run_hidden(cmd)?;
    if !out.status.success() {
        let _ = fs::remove_file(&vsix_path);
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("download failed: {}", err.trim()));
    }
    let res = install_local_vsix(&vsix_path, &vsx_root, Some(&safe));
    let _ = fs::remove_file(&vsix_path);
    res
}

/// Extract a local `.vsix` (ZIP) archive into `<vsx_root>/<folder>/` and parse `extension/package.json`.
pub fn install_local_vsix(
    vsix_path: &Path,
    vsx_root: &Path,
    preferred_dir: Option<&str>,
) -> Result<Extension, String> {
    if !vsix_path.is_file() {
        return Err(format!("file not found: {}", vsix_path.display()));
    }
    let tmp_name = format!(
        "_tmp_{}",
        preferred_dir
            .map(safe_ext_dir_name)
            .unwrap_or_else(|| "pkg".to_string())
    );
    let tmp_dir = vsx_root.join(&tmp_name);
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("create temp dir failed: {e}"))?;

    let mut cmd = Command::new("tar.exe");
    cmd.args([
        "-xf",
        vsix_path.to_str().ok_or("invalid vsix path")?,
        "-C",
        tmp_dir.to_str().ok_or("invalid extract dir")?,
    ]);
    let out = run_hidden(cmd)?;
    if !out.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("tar extract failed: {}", err.trim()));
    }

    let pkg_path = tmp_dir.join("extension").join("package.json");
    let raw_pkg = match fs::read_to_string(&pkg_path) {
        Ok(s) => s,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("missing extension/package.json: {e}"));
        }
    };
    let mut ext = match parse_vsx_package_json(&raw_pkg, &tmp_dir) {
        Ok(e) => e,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
    };

    let final_dir = vsx_root.join(safe_ext_dir_name(&ext.id));
    let _ = fs::remove_dir_all(&final_dir);
    fs::rename(&tmp_dir, &final_dir)
        .map_err(|e| format!("failed to finalize extension dir: {e}"))?;
    ext.vsx_dir = Some(final_dir);
    Ok(ext)
}

/// Parse an extracted VS Code `extension/package.json` into a WinInfer `Extension`.
pub fn parse_vsx_package_json(raw: &str, install_dir: &Path) -> Result<Extension, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("invalid package.json: {e}"))?;
    let name = v
        .get("name")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .ok_or("package.json missing name")?;
    let publisher = v
        .get("publisher")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("local");
    let id = format!("{publisher}.{name}");
    let display = v
        .get("displayName")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty() && !s.starts_with('%'))
        .unwrap_or(name)
        .to_string();
    let version = v
        .get("version")
        .and_then(|s| s.as_str())
        .unwrap_or("0.0.0")
        .to_string();
    let desc = v
        .get("description")
        .and_then(|s| s.as_str())
        .filter(|s| !s.starts_with('%'))
        .unwrap_or("Installed VS Code (.vsix) extension")
        .to_string();
    let cats: Vec<String> = v
        .get("categories")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let cat = category_from_vsx_list(&cats);

    let needs_js_host = v.get("main").is_some() || v.get("browser").is_some();
    let contributes = v.get("contributes");

    let contributed_themes: Vec<String> = contributes
        .and_then(|c| c.get("themes"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| t.get("label").and_then(|s| s.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let contributed_languages: Vec<String> = contributes
        .and_then(|c| c.get("languages"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|l| {
                    let lid = l.get("id").and_then(|s| s.as_str())?;
                    let exts: Vec<&str> = l
                        .get("extensions")
                        .and_then(|e| e.as_array())
                        .map(|ea| ea.iter().filter_map(|x| x.as_str()).collect())
                        .unwrap_or_default();
                    if exts.is_empty() {
                        Some(lid.to_string())
                    } else {
                        Some(format!("{lid} ({})", exts.join(", ")))
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let contributed_snippets = contributes
        .and_then(|c| c.get("snippets"))
        .and_then(|a| a.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    let contributed_commands: Vec<String> = contributes
        .and_then(|c| c.get("commands"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .take(12)
                .filter_map(|cmd| {
                    let title = cmd.get("title").and_then(|s| s.as_str()).unwrap_or("");
                    let cid = cmd.get("command").and_then(|s| s.as_str()).unwrap_or("");
                    if !title.is_empty() && !title.starts_with('%') {
                        Some(title.to_string())
                    } else if !cid.is_empty() {
                        Some(cid.to_string())
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let grammars_count = contributes
        .and_then(|c| c.get("grammars"))
        .and_then(|a| a.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    let mut features = Vec::new();
    if !contributed_themes.is_empty() {
        features.push(format!("{} theme(s): {}", contributed_themes.len(), contributed_themes.join(", ")));
    }
    if !contributed_languages.is_empty() {
        features.push(format!("{} language(s)", contributed_languages.len()));
    }
    if grammars_count > 0 {
        features.push(format!("{grammars_count} TextMate grammar(s)"));
    }
    if contributed_snippets > 0 {
        features.push(format!("{contributed_snippets} snippet pack(s)"));
    }
    if !contributed_commands.is_empty() {
        features.push(format!("{} command(s)", contributed_commands.len()));
    }
    if needs_js_host {
        features.push(
            "WinInfer does not execute this extension's JavaScript/TypeScript code".to_string(),
        );
    }
    if features.is_empty() {
        features.push("Installed .vsix package".to_string());
    }

    let readme_path = install_dir.join("extension").join("README.md");
    let readme_excerpt = fs::read_to_string(&readme_path)
        .ok()
        .map(|r| r.chars().take(1800).collect::<String>())
        .unwrap_or_default();

    let mut long_desc = desc.clone();
    if needs_js_host {
        long_desc.push_str("\n\nNote: This extension requires the VS Code JavaScript/TypeScript extension host. WinInfer currently reads its manifest and displays declared contributions, but does not execute the extension code or apply those contributions to editor behavior.");
    }
    if !readme_excerpt.is_empty() {
        long_desc.push_str("\n\n---\n");
        long_desc.push_str(&readme_excerpt);
    }

    let icon_path = v
        .get("icon")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .map(|rel| install_dir.join("extension").join(rel))
        .filter(|p| p.is_file());

    Ok(Extension {
        id,
        name: display,
        publisher: publisher.to_string(),
        version: version.clone(),
        category: cat,
        description: desc,
        long_desc,
        downloads: "vsix".to_string(),
        rating: "—".to_string(),
        builtin: false,
        icon: icon_for_category(cat),
        features,
        changelog: format!("v{version} — Installed from .vsix package."),
        custom_command: None,
        download_url: None,
        icon_url: None,
        icon_path,
        vsx_dir: Some(install_dir.to_path_buf()),
        verified: false,
        needs_js_host,
        contributed_themes,
        contributed_languages,
        contributed_snippets,
        contributed_commands,
    })
}

/// Scan `<local_dir>/vsx/*/extension/package.json` for installed `.vsix` extensions.
pub fn load_installed_vsx(local_dir: &Path, out: &mut Vec<Extension>) -> usize {
    let vsx_root = local_dir.join("vsx");
    let Ok(rd) = fs::read_dir(&vsx_root) else {
        return 0;
    };
    let mut count = 0usize;
    for ent in rd.flatten() {
        let dir = ent.path();
        if !dir.is_dir() {
            continue;
        }
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('_') {
            continue;
        }
        let pkg = dir.join("extension").join("package.json");
        if let Ok(raw) = fs::read_to_string(&pkg) {
            if let Ok(ext) = parse_vsx_package_json(&raw, &dir) {
                if !out.iter().any(|e| e.id == ext.id) {
                    out.push(ext);
                    count += 1;
                }
            }
        }
    }
    count
}

pub fn remove_vsx_dir(dir: &PathBuf) {
    let _ = fs::remove_dir_all(dir);
}

/// Download an extension PNG icon to cache and decode it into an `egui::ColorImage`.
pub fn fetch_and_decode_icon(id: &str, url: &str, local_dir: &Path) -> Option<ColorImage> {
    let cache_dir = local_dir.join("vsx").join("_icons");
    let _ = fs::create_dir_all(&cache_dir);
    let safe = safe_ext_dir_name(id);
    let icon_file = cache_dir.join(format!("{safe}.png"));
    if !icon_file.is_file() {
        let mut cmd = Command::new("curl.exe");
        cmd.args([
            "-sSL",
            "--fail",
            "--max-time",
            "10",
            "-o",
            icon_file.to_str()?,
            url,
        ]);
        let out = run_hidden(cmd).ok()?;
        if !out.status.success() {
            let _ = fs::remove_file(&icon_file);
            return None;
        }
    }
    decode_icon_file(&icon_file)
}

/// Decode a local PNG icon file and resize it down to at most 96x96 RGBA for low RAM.
pub fn decode_icon_file(path: &Path) -> Option<ColorImage> {
    let bytes = fs::read(path).ok()?;
    let img = image::load_from_memory(&bytes).ok()?;
    let resized = if img.width() > 96 || img.height() > 96 {
        img.resize(96, 96, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_open_vsx_search_response() {
        let raw = r#"{"extensions":[{"namespace":"dracula-theme","name":"theme-dracula","displayName":"Dracula Theme Official","description":"Official Dracula Theme","version":"2.25.1","downloadCount":7200000,"averageRating":4.8,"verified":true,"files":{"download":"https://open-vsx.org/api/dracula-theme/theme-dracula/2.25.1/file/dracula.vsix"}}]}"#;
        let list = parse_search_json(raw).expect("valid search json");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "dracula-theme.theme-dracula");
        assert_eq!(list[0].category, ExtCategory::Themes);
        assert!(list[0].verified);
        assert_eq!(list[0].downloads, "7.2M");
        assert!(list[0].download_url.is_some());
    }

    #[test]
    fn parse_package_json_extracts_contributions() {
        let pkg = r#"{
            "name": "sample-lang",
            "publisher": "acme",
            "displayName": "Sample Lang",
            "version": "1.2.0",
            "description": "Syntax and snippets",
            "categories": ["Programming Languages"],
            "main": "./out/extension.js",
            "contributes": {
                "themes": [{"label": "Sample Dark"}],
                "languages": [{"id": "sample", "extensions": [".smp", ".sm"]}],
                "snippets": [{"language": "sample", "path": "./snippets.json"}],
                "commands": [{"command": "sample.run", "title": "Sample: Run"}],
                "grammars": [{"language": "sample", "scopeName": "source.sample"}]
            }
        }"#;
        let ext = parse_vsx_package_json(pkg, Path::new("D:/tmp/ext")).expect("valid pkg");
        assert_eq!(ext.id, "acme.sample-lang");
        assert_eq!(ext.category, ExtCategory::Languages);
        assert!(ext.needs_js_host);
        assert!(ext.features.iter().any(|f| f.contains("does not execute")));
        assert!(ext.long_desc.contains("does not execute"));
        assert_eq!(ext.contributed_themes, vec!["Sample Dark"]);
        assert_eq!(ext.contributed_languages, vec!["sample (.smp, .sm)"]);
        assert_eq!(ext.contributed_snippets, 1);
        assert_eq!(ext.contributed_commands, vec!["Sample: Run"]);
    }

    #[test]
    fn url_encode_and_dir_sanitize() {
        assert_eq!(url_encode("tokyo night"), "tokyo%20night");
        assert_eq!(safe_ext_dir_name("ms-python.python"), "ms-python.python");
        assert_eq!(safe_ext_dir_name("bad/name:1"), "bad_name_1");
    }

    #[test]
    fn decode_minimal_png_icon() {
        let mut buf = Vec::new();
        let dyn_img = image::DynamicImage::new_rgba8(4, 4);
        dyn_img
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode test png");
        let tmp = std::env::temp_dir().join("wininfer_test_icon.png");
        fs::write(&tmp, &buf).expect("write test png");
        let img = decode_icon_file(&tmp);
        let _ = fs::remove_file(&tmp);
        assert!(img.is_some(), "should decode valid 4x4 PNG");
    }
}
