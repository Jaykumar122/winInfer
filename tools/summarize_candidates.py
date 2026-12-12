import json
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

os.environ["HF_HOME"] = r"D:\WinInfer\cache\huggingface"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"D:\WinInfer\cache\huggingface\hub"

meta_dir = Path(r"D:\WinInfer\models\qwen4-35b-a3b\metadata")
data = json.loads((meta_dir / "hf_repo_comparison.json").read_text(encoding="utf-8"))

focus_repos = [
    "ggml-org/Qwen4-35B-A3B-GGUF",
    "yan2026/Qwen4-35B-A3B-GGUF",
    "OpenferenceLabs/Qwen4-35B-A3B-GGUF",
    "lmstudio-community/Qwen4-35B-A3B-GGUF",
    "mradermacher/Qwen4-35B-A3B-GGUF",
    "unsloth/Qwen4-35B-A3B-GGUF",
]

for repo in focus_repos:
    info = data[repo]
    print(f"\n=== {repo} (rev {info['sha'][:12]}, modified {info['lastModified']}) ===")
    for f in info["files"]:
        name = f["rfilename"]
        size_gb = (f["size"] or 0) / (1024**3)
        if name.endswith(".gguf") or "readme" in name.lower() or name.endswith(".json"):
            print(f"  {name:65s} | {size_gb:7.3f} GiB | {f['size']} B | sha256={str(f['lfs_sha256'])[:16]}")

# Download small metadata files from Qwen/Qwen4-35B-A3B and READMEs from top candidates
small_downloads = [
    ("Qwen/Qwen4-35B-A3B", "config.json", "base_config.json"),
    ("Qwen/Qwen4-35B-A3B", "tokenizer_config.json", "base_tokenizer_config.json"),
    ("Qwen/Qwen4-35B-A3B", "generation_config.json", "base_generation_config.json"),
    ("ggml-org/Qwen4-35B-A3B-GGUF", "README.md", "ggml_org_README.md"),
    ("unsloth/Qwen4-35B-A3B-GGUF", "README.md", "unsloth_README.md"),
    ("lmstudio-community/Qwen4-35B-A3B-GGUF", "README.md", "lmstudio_README.md"),
    ("OpenferenceLabs/Qwen4-35B-A3B-GGUF", "README.md", "openference_README.md"),
    ("yan2026/Qwen4-35B-A3B-GGUF", "README.md", "yan2026_README.md"),
]

for repo, fname, outname in small_downloads:
    try:
        p = hf_hub_download(repo_id=repo, filename=fname, local_dir=str(meta_dir / "raw"))
        Path(meta_dir / outname).write_bytes(Path(p).read_bytes())
        print(f"Downloaded {repo}/{fname} -> {outname}")
    except Exception as e:
        print(f"Skip {repo}/{fname}: {e}")
