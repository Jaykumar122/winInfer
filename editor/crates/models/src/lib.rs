//! Hugging Face GGUF model discovery, local registry scanning, engine compatibility
//! inspection, RAM/VRAM fit verdicts, and single-file streaming downloads (Phase 1).

pub mod compat;
pub mod hf;
pub mod scanner;

pub use compat::{
    check_compat, check_fit, CompatBadge, EngineCaps, FitVerdict,
};
pub use hf::{
    DownloadProgress, HfClient, HfFile, HfFileGroup, HfRepoInfo, HfSearchResult,
};
pub use scanner::{scan_local_models, LocalModelEntry};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn spawn_once_http(
        handler: impl Fn(&str, &[(String, String)]) -> (String, Vec<(String, String)>, Vec<u8>)
            + Send
            + Sync
            + 'static,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}");
        let handler = Arc::new(handler);
        let jh = thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                let _ = reader.read_line(&mut req_line);
                let path = req_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                let mut hdrs = Vec::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        hdrs.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
                    }
                }
                let (status, extra_hdrs, body) = handler(&path, &hdrs);
                let mut writer = stream;
                let _ = write!(writer, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n", body.len());
                for (k, v) in extra_hdrs {
                    let _ = write!(writer, "{k}: {v}\r\n");
                }
                let _ = write!(writer, "\r\n");
                let _ = writer.write_all(&body);
                let _ = writer.flush();
            }
        });
        (url, jh)
    }

    #[test]
    fn hf_search_parses_compat_and_gated() {
        let body = r#"[
            {"id":"ggml-org/Qwen4-35B-A3B-GGUF","downloads":50000,"likes":120,"gated":false,"tags":["gguf","qwen4exp"]},
            {"id":"meta-llama/Llama-3-8B-GGUF","downloads":99999,"likes":800,"gated":"manual","tags":["gguf","llama"]}
        ]"#
        .as_bytes()
        .to_vec();
        let (url, jh) = spawn_once_http(move |path, _| {
            assert!(path.starts_with("/api/models?search=qwen"));
            ("200 OK".into(), vec![("Content-Type".into(), "application/json".into())], body.clone())
        });
        let client = HfClient::new(url, None).unwrap();
        let caps = EngineCaps::default();
        let hits = client.search_gguf("qwen", 10, &caps).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].compat, CompatBadge::Compatible);
        assert!(!hits[0].gated);
        assert_eq!(hits[1].compat, CompatBadge::Unsupported);
        assert!(hits[1].gated);
        jh.join().unwrap();
    }

    #[test]
    fn hf_repo_info_accepts_oid_and_sha256_and_groups_shards() {
        let body = r#"{
            "id":"ggml-org/Qwen4-35B-A3B-GGUF",
            "sha":"abc123",
            "gated":false,
            "cardData":{"license":"apache-2.0"},
            "gguf":{"architecture":"qwen4exp"},
            "siblings":[
                {"rfilename":"Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf","size":1048576,"lfs":{"oid":"deadbeef01"}},
                {"rfilename":"Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf","size":2097152,"lfs":{"sha256":"cafebabe02"}},
                {"rfilename":"mtp-Qwen4-35B-A3B-Q4_0.gguf","size":524288,"lfs":{"sha256":"sha256:aaa111"}},
                {"rfilename":"mmproj-qwen4-f16.gguf","size":262144,"lfs":{"oid":"bbb222"}},
                {"rfilename":"README.md","size":100}
            ]
        }"#
        .as_bytes()
        .to_vec();
        let (url, jh) = spawn_once_http(move |_, _| {
            ("200 OK".into(), vec![("Content-Type".into(), "application/json".into())], body.clone())
        });
        let client = HfClient::new(url, None).unwrap();
        let caps = EngineCaps::default();
        let info = client
            .repo_info("ggml-org/Qwen4-35B-A3B-GGUF", &caps, 32768, 28000, 4096)
            .unwrap();
        assert_eq!(info.license.as_deref(), Some("apache-2.0"));
        assert_eq!(info.compat, CompatBadge::Compatible);
        assert_eq!(info.groups.len(), 3);
        let shard_grp = info.groups.iter().find(|g| g.files.len() == 2).unwrap();
        assert_eq!(shard_grp.files[0].sha256.as_deref(), Some("deadbeef01"));
        assert_eq!(shard_grp.files[1].sha256.as_deref(), Some("cafebabe02"));
        assert_eq!(shard_grp.fit, FitVerdict::Fits);
        let mtp_grp = info.groups.iter().find(|g| g.files[0].role == "mtp").unwrap();
        assert_eq!(mtp_grp.files[0].sha256.as_deref(), Some("aaa111"));
        let mm_grp = info.groups.iter().find(|g| g.files[0].role == "mmproj").unwrap();
        assert_eq!(mm_grp.files[0].sha256.as_deref(), Some("bbb222"));
        jh.join().unwrap();
    }

    #[test]
    fn hf_download_strips_auth_on_cross_host_redirect_and_renames() {
        let saw_auth_on_cdn = Arc::new(Mutex::new(None::<String>));
        let saw_clone = Arc::clone(&saw_auth_on_cdn);
        let cdn_payload = b"GGUF-TEST-PAYLOAD-123456".to_vec();
        let cdn_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_port = cdn_listener.local_addr().unwrap().port();
        let cdn_jh = thread::spawn(move || {
            if let Ok((stream, _)) = cdn_listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = h.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("authorization") {
                            *saw_clone.lock().unwrap() = Some(v.trim().to_string());
                        }
                    }
                }
                let mut w = stream;
                let _ = write!(
                    w,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    cdn_payload.len()
                );
                let _ = w.write_all(&cdn_payload);
                let _ = w.flush();
            }
        });

        let (hf_url, hf_jh) = spawn_once_http(move |_, hdrs| {
            assert!(hdrs.iter().any(|(k, v)| k == "authorization" && v == "Bearer secret-tok"));
            (
                "302 Found".into(),
                vec![("Location".into(), format!("http://localhost:{cdn_port}/blob.gguf"))],
                Vec::new(),
            )
        });

        let tmp = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join(format!("models_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let client = HfClient::new(hf_url, Some("secret-tok".into())).unwrap();
        let cancel = AtomicBool::new(false);
        let mut saw_done = false;
        let path = client
            .download_file("org/repo", "test-model.gguf", &tmp, &cancel, |p| {
                if p.done {
                    saw_done = true;
                }
            })
            .unwrap();
        assert!(saw_done);
        assert_eq!(std::fs::read(&path).unwrap(), b"GGUF-TEST-PAYLOAD-123456");
        assert!(!tmp.join("test-model.gguf.part").exists());
        assert!(saw_auth_on_cdn.lock().unwrap().is_none(), "Authorization header MUST NOT leak cross-host!");

        hf_jh.join().unwrap();
        cdn_jh.join().unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fit_verdict_classification() {
        let caps = EngineCaps::default();
        assert_eq!(check_fit(10 * 1024 * 1024 * 1024, 32768, 28000, 4096, &caps), FitVerdict::Fits);
        assert_eq!(check_fit(28 * 1024 * 1024 * 1024, 32768, 24000, 8192, &caps), FitVerdict::Tight);
        assert_eq!(check_fit(50 * 1024 * 1024 * 1024, 32768, 28000, 4096, &caps), FitVerdict::WontFit);
    }
}
