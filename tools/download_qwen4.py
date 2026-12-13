import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ["TEMP"] = r"D:\WinInfer\temp"
os.environ["TMP"] = r"D:\WinInfer\temp"

PROV_PATH = Path(r"D:\WinInfer\manifests\WININFER_CAMPAIGN_001_MODEL_PROVENANCE.json")
DL_DIR = Path(r"D:\WinInfer\models\qwen4-35b-a3b\downloads")
VERIFIED_DIR = Path(r"D:\WinInfer\models\qwen4-35b-a3b\verified")

DL_DIR.mkdir(parents=True, exist_ok=True)
VERIFIED_DIR.mkdir(parents=True, exist_ok=True)

prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
repo = prov["selected_repo"]
rev = prov["selected_revision"]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def download_resumable(url: str, dest: Path, expected_size: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"[SKIP] {dest.name} already complete ({expected_size} bytes)")
        return

    existing = part.stat().st_size if part.exists() else 0
    if existing > expected_size:
        part.unlink()
        existing = 0

    headers = {"User-Agent": "WinInfer/0.1"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"[RESUME] {dest.name} from byte {existing} / {expected_size}")
    else:
        print(f"[START] {dest.name} ({expected_size / (1024**3):.3f} GiB)")

    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    last_log = t0
    downloaded = existing

    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
        if mode == "wb" and existing > 0:
            downloaded = 0
        with part.open(mode) as f:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                now = time.time()
                if now - last_log >= 15.0:
                    pct = 100.0 * downloaded / expected_size
                    mbps = (downloaded - existing) / max(now - t0, 1e-6) / (1024 * 1024)
                    print(f"  {dest.name}: {pct:.2f}% ({downloaded}/{expected_size}) @ {mbps:.2f} MiB/s", flush=True)
                    last_log = now

    if part.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {expected_size}")
    part.replace(dest)
    print(f"[DONE] {dest.name} downloaded in {time.time() - t0:.1f}s", flush=True)

for entry in prov["files"]:
    fname = entry["filename"]
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
    dest = DL_DIR / fname
    download_resumable(url, dest, entry["size_bytes"])

    print(f"[HASH] Verifying SHA-256 of {fname}...", flush=True)
    actual = sha256_file(dest)
    if actual.lower() != entry["expected_sha256"].lower():
        raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {entry['expected_sha256']}")
    print(f"[OK] {fname} SHA-256 verified: {actual}", flush=True)

    # Hardlink into verified/ to preserve downloads unchanged without doubling 30.6 GiB disk usage
    vdest = VERIFIED_DIR / fname
    if not vdest.exists():
        os.link(dest, vdest)
    entry["status"] = "verified"

PROV_PATH.write_text(json.dumps(prov, indent=2), encoding="utf-8")
print("ALL FILES DOWNLOADED AND VERIFIED.", flush=True)
